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
        view::{Candidate, RequestFacts, Role, WorkerId},
    },
    stages::cost_terms::{Coefficients, CostTerm, LoadField},
    tests::logs::subscribe,
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::{Lease, LeaseId, Membership, Side},
    },
};

mod charged;
mod drift;
pub(super) mod due_refresh;
mod follows;
pub(super) mod index;
mod interleaved;
mod limited;
mod load_gates;
pub(super) mod load_panics;
pub(super) mod look;
mod measure;
mod own_ceiling;
mod pub_latch;
mod ranks;
mod refused;
mod restate_panics;
mod shared;
mod signals;
mod starting;
mod window;
pub(super) use index::run_the_rebind_step;
pub(super) use interleaved::{
    run_the_crossing_step, run_the_latch_step, run_the_stated_step, run_the_wait_step,
};

const MODEL: &str = "model-a";
const QUEUED: CostTerm = CostTerm::Load(LoadField::Queued);
const MAX_AGE: Duration = Duration::from_secs(15);
const COUNT_ONLY: Hold = Hold::NONE;

impl Admitted {
    pub(crate) fn binding_armed_for_test(&self) -> (bool, bool) {
        let on = self.binding.is_some();
        (on, on)
    }

    pub(crate) fn staffed_into(
        &self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        listed: (&super::Workers, &[WorkerId], Option<&[u32]>),
        loads: Option<&LoadSnapshot>,
        (clock, now): (&DecisionClock, Instant),
        deferred: &mut super::DeferredDrops,
    ) -> (bool, u64) {
        let cut_id = listed.2.map_or(0, |cut| {
            let h = cut.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &x| {
                (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3)
            });
            if h == 0 {
                1
            } else {
                h
            }
        });
        let list = (listed.0, None, listed.1, listed.2, cut_id);
        let loads = loads.map(|l| Arc::new(l.clone()));
        self.staffed_into_pools(
            load_limits,
            &[Some((pool, list))],
            loads.as_ref(),
            (clock, now, false),
            deferred,
            (|_| true, |_| {}),
        )
    }

    pub(crate) fn staffed(
        &self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        listed: (&super::Workers, &[WorkerId], Option<&[u32]>),
        loads: Option<&LoadSnapshot>,
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        let mut deferred = super::DeferredDrops::default();
        self.staffed_into(
            load_limits,
            pool,
            listed,
            loads,
            (clock, now),
            &mut deferred,
        )
        .0
    }

    pub(crate) fn staffed_published(
        &self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        list: super::JoinList<'_>,
        loads: Option<&LoadSnapshot>,
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        let mut deferred = super::DeferredDrops::default();
        let loads = loads.map(|l| Arc::new(l.clone()));
        self.staffed_into_pools(
            load_limits,
            &[Some((pool, list))],
            loads.as_ref(),
            (clock, now, false),
            &mut deferred,
            (|_| true, |_| {}),
        )
        .0
    }

    pub(crate) fn untold_counts(&self) -> usize {
        self.untold.len()
    }

    pub(crate) fn untold_sent(&self, pool: usize, row: &Candidate) -> u32 {
        let facts = RequestFacts::default();
        let counts = self.untold.iter().filter(|(of, _)| *of == pool);
        counts
            .map(|(_, count)| count.read(&facts, row).requests)
            .sum()
    }

    pub(crate) fn untold_holds(&self) -> bool {
        let facts = RequestFacts::default();
        let mut counts = self.untold.iter();
        counts.any(|(_, count)| count.pass(&facts).holds_any())
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn kept_locked(&self) -> bool {
        self.kept.is_locked()
    }

    pub(crate) fn retained_rooms(&self) -> (usize, usize, usize) {
        let kept = self.kept.lock();
        let published = self.admissions.iter().map(|of| of.rooms.load().len()).sum();
        (kept.known.len(), kept.known_by_number.len(), published)
    }

    pub(crate) fn published_room(&self, admission: usize, model: &str) -> Option<Arc<LoadLimits>> {
        self.admissions
            .get(admission)?
            .rooms
            .load()
            .get(model)
            .cloned()
    }
}

impl super::KnownRooms {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Single(..) => 1,
            Self::Small(entries) => entries.len(),
            Self::Map(map) => {
                let mut count = 0;
                map.for_each(&mut |_, _| count += 1);
                count
            }
        }
    }
}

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
        request_terms: super::RequestTerms::default(),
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

fn room_of(rules: impl FnOnce(&mut Admitted) -> Vec<LoadLimitRule>, workers: usize) -> Room {
    room_holding(COUNT_ONLY, rules, workers)
}

fn room_holding(
    hold: Hold,
    rules: impl FnOnce(&mut Admitted) -> Vec<LoadLimitRule>,
    workers: usize,
) -> Room {
    let mut admitted = Admitted::new(1);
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

    fn loads(&self, queued: &[(usize, i32)], at: Instant) -> Arc<LoadSnapshot> {
        let each: Vec<_> = queued
            .iter()
            .map(|&(worker, queued)| (worker, queued, at))
            .collect();
        self.loads_each(&each)
    }

    fn loads_each(&self, reports: &[(usize, i32, Instant)]) -> Arc<LoadSnapshot> {
        let reports = reports.iter().map(|&(worker, queued, at)| {
            let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
            report.sampled_at = Some(at);
            (self.workers[worker].url().to_owned(), report)
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    }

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

    fn pick(&self, seed: u64, worker: usize, part: Part) -> bool {
        let target = Target {
            id: self.ids[worker],
            ..Target::default()
        };
        let load_limits = &self.load_limits;
        self.admitted
            .record(Key::Seed(seed), load_limits, part, FIRST, &target)
    }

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
            output: 0,
        };
        self.admitted.sent(self.ids[worker], 0, part);
    }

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
            output: 0,
        };
        self.admitted.sent(self.ids[worker], 0, part);
    }
}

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

fn request(priority: i32) -> RequestFacts<'static> {
    RequestFacts {
        model: MODEL,
        priority,
        prompt_tokens: 100,
        ..RequestFacts::default()
    }
}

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
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first().0, 151.0, "counted once behind a restate");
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
    let table = [
        (0, 499, true),
        (0, 5000, true),
        (500, 5000, true),
        (501, 5000, true),
        (999, 5000, true),
        (1000, 1, false),
    ];
    for (sent, tokens, passes) in table {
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
                output: 0,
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
        output: 0,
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
        output: 0,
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
        output: 0,
    };
    assert!(room.pick(1, 0, part) && room.pick(2, 0, part));
    assert!(room.load_limits.open(), "two tenths, under its share");
    assert!(room.pick(3, 0, part));
    assert!(room.first().0 > 0.3, "their sum reads a step over");
    assert!(!room.load_limits.open(), "three tenths reach it");
}

#[test]
fn a_worker_that_is_not_ready_is_counted_no_more() {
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
}

#[test]
fn a_load_limit_keeps_reading_an_old_report() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1), (1, 4)], start), start);
    let read = (room.first(), room.overloaded(0), room.overloaded(1));
    assert_eq!(read, ((5.0, 8.0, 2), false, true));
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(7_200));
    assert_eq!(
        (room.first(), room.overloaded(0), room.overloaded(1)),
        read,
        "two hours on, each report is read as it stands"
    );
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
    drop(first);
    room.admitted.swept(&room.clock, start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
}

fn ranked(url: &str, rank: Option<usize>, ranks: Option<usize>) -> Arc<dyn Worker> {
    let mut spec = WorkerSpec::new(url.to_owned());
    (spec.dp_rank, spec.dp_size) = (rank, ranks);
    let worker = <BasicWorkerBuilder>::from_spec(spec)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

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
            output: 0,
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
    assert_eq!(
        judge(&standing.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    assert_eq!(passed(&later.admitted), [("batch".to_owned(), 2)]);
    let mut other = Admitted::new(1);
    other.admit("other", (i32::MIN, -1), rules(), COUNT_ONLY, [0]);
    other.succeed(&later.admitted);
    let mut back = Admitted::new(1);
    back.admit("batch", (i32::MIN, -1), rules(), COUNT_ONLY, [0]);
    back.succeed(&other);
    assert_eq!(passed(&back), [("batch".to_owned(), 0)]);
}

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
    let waits = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
    let turn = Some((Some(-100), [1, 0, 0, 0, 0, 0]));
    assert_eq!(told, [(batch.to_owned(), turn, waits, 2_000_000)]);
}

#[test]
fn a_worker_registered_again_at_its_address_is_counted_by_its_new_object() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)], 1);
    let start = Instant::now();
    let loads = room.loads(&[(0, 2)], start);
    room.staffed(&loads, start);
    assert_eq!(room.first(), (2.0, 10.0, 1));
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

#[test]
fn a_list_asked_behind_its_successor_holds_its_object_only_while_it_stands() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)], 1);
    let start = Instant::now();
    let loads = room.loads(&[(0, 2)], start);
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

#[test]
fn a_list_asked_under_a_cut_enters_the_workers_of_the_cut_alone() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let room = room(vec![load_limit(&terms, 4.0, Some(&tally))], 3);
    let start = Instant::now();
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
    room.admitted.swept(&room.clock, later);
    assert_eq!(room.first(), (4.0, 8.0, 2));
}

#[test]
fn an_entry_takes_the_object_at_its_members_place_in_a_list_under_a_cut() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)], 3);
    let start = Instant::now();
    let loads = room.loads(&[(0, 1), (1, 7), (2, 2)], start);
    let cut = Some(&[0, 2][..]);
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

#[test]
fn a_list_that_holds_an_object_outside_its_cut_keeps_no_entry_on_it() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)], 2);
    let start = Instant::now();
    let loads = room.loads(&[(0, 2), (1, 5)], start);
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
    assert_eq!(both.len(), 2);
    assert_eq!(room.first(), (2.0, 10.0, 1), "the object a list counts");
}

thread_local! {
    static BETWEEN: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

pub(super) fn run_the_set_step() {
    if let Some(mut step) = BETWEEN.with(RefCell::take) {
        step();
        BETWEEN.with(|between| *between.borrow_mut() = Some(step));
    }
}

fn between(step: impl FnMut() + 'static) {
    BETWEEN.with(|between| *between.borrow_mut() = Some(Box::new(step)));
}

pub(crate) fn on_set_step(step: impl FnMut() + 'static) {
    between(step);
}

pub(crate) fn clear_set_step() {
    BETWEEN.with(|between| *between.borrow_mut() = None);
}

thread_local! {
    static AT_THE_REJUDGE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static AT_THE_ROOM_STEP: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(super) fn run_the_rejudge_step() {
    if let Some(step) = AT_THE_REJUDGE.try_with(RefCell::take).ok().flatten() {
        step();
    }
}

pub(super) fn at_the_rejudge(step: impl FnOnce() + 'static) {
    AT_THE_REJUDGE.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

pub(super) fn run_the_room_step() {
    if let Some(step) = AT_THE_ROOM_STEP.try_with(RefCell::take).ok().flatten() {
        step();
    }
}

pub(super) fn run_the_binding_step() {
    run_the_set_step();
    run_the_room_step();
}

pub(crate) fn at_the_room_step(step: impl FnOnce() + 'static) {
    AT_THE_ROOM_STEP.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

pub(super) fn at_the_crossing(step: impl FnMut() + 'static) {
    interleaved::at_the_crossing(step);
}

#[test]
fn a_send_that_lands_behind_its_members_leaving_counts_on_no_worker() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let mut room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 2);
    let start = Instant::now();
    let loads = room.loads(&[(0, 5), (1, 2)], start);
    room.staffed(&loads, start);
    assert_eq!(room.first(), (7.0, 20.0, 2));
    let second = room.ids[1];
    let stays: Arc<[Arc<dyn Worker>]> = room.workers[..1].iter().cloned().collect();
    drop(std::mem::replace(&mut room.workers, stays));
    room.ids.truncate(1);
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
        output: 0,
    };
    room.admitted.sent(second, 0, part);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(room.first(), (5.0, 10.0, 1), "no send behind its member");
    room.admitted.swept(&room.clock, start);
    assert_eq!(room.first(), (5.0, 10.0, 1));
}

#[test]
fn a_judgment_inside_a_restate_reads_the_worker_as_it_stood() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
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
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 8.0)];
    let room = Rc::new(room(vec![load_limit(&terms, 20.0, Some(&tally))], 1));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 12)], start), start);
    let (passed, held) = (Some(Judged::Passed), Some(Judged::WouldHold));
    assert_eq!(judge(&room.load_limits, &request(-100)), passed, "12 of 20");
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
    let later = start + Duration::from_secs(1);
    room.workers[0].set_status(WorkerStatus::NotReady);
    room.admitted.swept(&room.clock, later);
    assert_eq!(room.first(), (0.0, 0.0, 0));
    assert_eq!(judged(), Some(Judged::WouldHold), "nobody is counted");
    room.workers[0].set_status(WorkerStatus::Ready);
    let fresh = room.loads(&[(0, 3)], later);
    room.admitted.reported(&fresh, &room.clock, later);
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

    let next = list(2, 2);
    drop(std::mem::replace(&mut room.workers, Arc::clone(&next)));
    room.admitted.swept(&room.clock, start);
    room.admitted
        .uses(|row| panic!("no row between two lists: {row:?}"));
    assert!(!room.load_limits.unstaffed(), "no pool with no worker");
    assert!(room.load_limits.unlisted(), "no list stands");
    assert!(!room.load_limits.unlisted(), "said once");
    room.admitted.swept(&room.clock, start);
    assert!(room.load_limits.unlisted(), "and again by the next pass");

    room.ids = next.iter().map(|worker| worker_id(&**worker)).collect();
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
    assert!(!room.load_limits.unstaffed() && !room.load_limits.unlisted());

    let empty = list(4, 0);
    drop(std::mem::replace(&mut room.workers, Arc::clone(&empty)));
    drop(next);
    room.ids.clear();
    room.staffed(&room.loads(&[], start), start);
    assert!(room.load_limits.unstaffed(), "its list stands empty");
    assert!(!room.load_limits.unlisted());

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
    let room = room(vec![queued_and_sent(4.0)], 2);
    let start = Instant::now();
    assert!(!room.load_limits.unlisted(), "no pass ran");
    room.admitted.swept(&room.clock, start);
    assert!(!room.load_limits.unstaffed(), "no pool with no worker");
    assert!(room.load_limits.unlisted(), "no list was asked");
    assert!(!room.load_limits.unlisted(), "said once");
    room.admitted.swept(&room.clock, start);
    assert!(room.load_limits.unlisted(), "and again by the next pass");

    room.admitted.swept(&room.clock, start);
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
    assert!(!room.load_limits.unstaffed() && !room.load_limits.unlisted());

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
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first().0, 151.0, "behind a restate");
    room.admitted
        .swept(&room.clock, sent + Duration::from_millis(500));
    assert_eq!(room.first().0, 151.0, "and behind the next");
    room.send(&tally, 0, 100, sent);
    room.admitted
        .swept(&room.clock, sent + Duration::from_millis(600));
    assert_eq!(room.first().0, 202.0, "the two counts, one sum");
    let reported = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 0)], reported);
    room.admitted.reported(&loads, &room.clock, reported);
    assert_eq!(room.first().0, 0.0, "ended by the report");
}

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
        output: 0,
    };
    room.admitted.sent(room.ids[0], 0, part);
    lease
}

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

#[test]
fn an_own_count_follows_the_count_its_standing_one_follows() {
    let terms = [(CostTerm::SentRequests, 1.0)];
    let own = |settings| Arc::new(DispatchCredit::new(settings));
    let plain = SentSettings::default();
    let rooms = [(); 3].map(|()| keeping(&terms, 4.0, &own(plain), 1));
    for at in [1, 2] {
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

    let one = list(10, 1);
    asked(&one, &reports(&[(&one[0], 4)]));
    closes_nothing("a report-only limit cannot hold a ticket");

    drop((empty, one));
    room.admitted.swept(&room.clock, start);
    closes_nothing("between two lists of the encoders");
    room.admitted.swept(&room.clock, start);
    closes_nothing("and at each later pass");

    let next = list(20, 1);
    asked(&next, &reports(&[(&next[0], 3)]));
    assert!(
        room.load_limits.open() && room.load_limits.candidate(part),
        "under its limit the next list's encoder has room"
    );
}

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
    // The greatest id comes first, an order that a search of ascending ids misses.
    let mut all = room.ids.clone();
    all.extend([WorkerId(0), WorkerId(u64::MAX)]);
    all.sort_unstable_by_key(|id| Reverse(id.0));
    room.admitted.membership(&Membership::Snapshot(&all));
    assert_eq!(listed(), [true; 6], "each listed worker is named");
    let some = [room.ids[4], WorkerId(9_001), room.ids[0], room.ids[2]];
    room.admitted.membership(&Membership::Snapshot(&some));
    assert_eq!(listed(), [true, false, true, false, true, false]);
    assert_eq!(room.admitted.listed_born(), took, "nobody was taken since");
}

#[test]
fn a_booked_send_reaches_every_admission_that_counts_its_worker() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = || {
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            4.0,
            Some(&tally),
        )]
    };
    let mut admitted = Admitted::new(2);
    admitted.admit("batch", (i32::MIN, -1), rules(), COUNT_ONLY, [0]);
    admitted.admit("other", (i32::MIN, -1), rules(), COUNT_ONLY, [1]);
    let rooms = [0, 1].map(|admission| admitted.load_limits(admission, MODEL));
    let rooms = rooms.map(|room| room.expect("the admission is on"));
    let workers = list(0, 1);
    let ids: Vec<_> = workers.iter().map(|worker| worker_id(&**worker)).collect();
    let (clock, now) = (DecisionClock::new(), Instant::now());
    let staff = |room: &Arc<LoadLimits>| {
        admitted.staffed(room, 0, (&workers, &*ids, None), None, &clock, now);
    };
    staff(&rooms[0]);
    let loads = || super::booked::tests::on_workers(&admitted).0;
    let part = Part {
        tokens: 100,
        uncached: 0,
        output: 0,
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
    assert!(admitted.sent_booked((0, key), FIRST, (ids[0], 0), (part, None)));
    assert_eq!(
        loads(),
        [[1.0], [1.0]],
        "the other admission's member takes the send"
    );
    assert!(admitted.record(key, &rooms[0], part, FIRST, &picked));
    assert!(admitted.sent_booked((0, key), FIRST, (ids[0], 0), (part, None)));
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

/// A queue depth, beside the value `held` that [`expiring_queued_rule`] ends by its age.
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
            values: vec![NamedValue {
                name: "held".into(),
                unit: "tokens".into(),
                value: 0.0,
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

/// A queue rule that also sums `held`, named to `admitted` as its one signal: a worker's part
/// ends when the value is [`MAX_AGE`] old.
fn expiring_queued_rule(admitted: &mut Admitted, bound: f64) -> LoadLimitRule {
    use crate::load::signals::SignalColumn;

    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    admitted.name_signals(std::slice::from_ref(&held));
    LoadLimitRule {
        signals: [(held, 1.0)].into_iter().collect(),
        ..load_limit(&[(QUEUED, 1.0)], bound, None)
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

    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission on");
    let list: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(
        &load_limits,
        0,
        (&list, &*ids, None),
        Some(&initial),
        &clock,
        now,
    );
    admitted.reported(&initial, &clock, now);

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

    // Publish worker 0's fresh sample well before t3's values expire (accounting for the 20 ms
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

    let mut admitted = Admitted::new(1);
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
        0,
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

    let t1 = t0 + Duration::from_millis(10);
    let old_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
    let old_ids = [worker_id(&*a1)];
    admitted.staffed(
        &load_limits,
        0,
        (&old_list, &old_ids, None),
        None,
        &clock,
        t1,
    );
    drop(old_list);
    admitted.swept(&clock, t1);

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

    let mut admitted = Admitted::new(2);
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
        0,
        (&list_a, &*ids_a, None),
        Some(&initial),
        &clock,
        now,
    );

    for count in &reads {
        count.store(0, Relaxed);
    }
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim_b, 0, (&empty, &[], None), None, &clock, now);
    let empty_reads: usize = reads.iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(
        empty_reads, 0,
        "joining an empty list must not rebuild the URL index for existing workers"
    );

    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&extra)]);
    let ids_b = [worker_id(&*extra)];
    admitted.staffed(&lim_b, 0, (&list_b, &ids_b, None), None, &clock, now);
    let new_list_reads: usize = reads.iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(
        new_list_reads, 0,
        "joining a new list must not rebuild the URL index for existing workers"
    );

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

    let mut admitted = Admitted::new(2);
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
    admitted.staffed(&lim0, 0, (&list, &ids, None), Some(&s0), &clock, t0);
    admitted.staffed(&lim1, 0, (&list, &ids, None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);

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
async fn dropping_a_pool_before_a_join_prunes_its_index_entries_and_deadlines() {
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

    let mut admitted = Admitted::new(2);
    let rule_a = expiring_queued_rule(&mut admitted, 5.0);
    let rule_b = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("batch-a", (i32::MIN, -1), vec![rule_a], COUNT_ONLY, [0]);
    admitted.admit("batch-b", (i32::MIN, -1), vec![rule_b], COUNT_ONLY, [1]);
    let lim_a = admitted.load_limits(0, MODEL).expect("admission a");
    let lim_b = admitted.load_limits(1, "model-b").expect("admission b");
    let list_a: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a, &*ids_a, None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);

    for count in &reads {
        count.store(0, Relaxed);
    }
    drop(list_a);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim_b, 0, (&empty, &[], None), None, &clock, t0);
    let empty_reads: usize = reads.iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(
        empty_reads, 0,
        "joining an empty list after a pool drops must not read departing workers' URLs"
    );
    assert_eq!(
        admitted.kept.lock().by_url.len(),
        0,
        "the join's pass must drop the index entries of the keys it retires"
    );
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        0,
        "and their deadlines"
    );
    assert!(index::index_matches_bindings(&admitted));

    // Rejoin worker 0 with a later deadline before the sweep, which must keep worker 0's
    // current binding and deadline.
    let t1 = t0 + Duration::from_secs(1);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t1);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let list_rejoin: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    admitted.staffed(
        &lim_a,
        0,
        (&list_rejoin, &ids_a[..1], None),
        Some(&s1),
        &clock,
        t1,
    );

    let t2 = t1 + Duration::from_secs(1);
    admitted.swept(&clock, t2);
    {
        let kept = admitted.kept.lock();
        assert_eq!(kept.by_url.len(), 1, "only the rejoined worker is indexed");
        assert_eq!(
            kept.expiries.len(),
            1,
            "only the rejoined worker's deadline is indexed"
        );
    }
    assert!(index::index_matches_bindings(&admitted));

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

    let t5 = t4 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t5);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t5);
    drop(list_rejoin);
    admitted.staffed(&lim_b, 0, (&empty, &[], None), None, &clock, t5);

    let t6 = t5 + Duration::from_secs(1);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t6);
    monitor.flush_pushed_for_test();
    let s6 = monitor.load_snapshot();
    let list_rejoin2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    admitted.staffed(
        &lim_a,
        0,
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

    let mut admitted = Admitted::new(2);
    let rule_a = expiring_queued_rule(&mut admitted, 5.0);
    let rule_b = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("batch-a", (i32::MIN, -1), vec![rule_a], COUNT_ONLY, [0]);
    admitted.admit("batch-b", (i32::MIN, -1), vec![rule_b], COUNT_ONLY, [1]);
    let lim_a = admitted.load_limits(0, MODEL).expect("admission a");
    let lim_b = admitted.load_limits(1, "model-b").expect("admission b");
    let list_a: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a, &*ids_a, None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);

    drop(list_a);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim_b, 0, (&empty, &[], None), None, &clock, t0);
    assert_eq!(
        admitted.valid_through.load(Relaxed),
        u64::MAX,
        "retiring the only pool must not leave retired deadlines in valid_through"
    );

    let t1 = t0 + Duration::from_secs(1);
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t1);
    }
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let list_rejoin: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    admitted.staffed(
        &lim_a,
        0,
        (&list_rejoin, &*ids_a, None),
        Some(&s1),
        &clock,
        t1,
    );

    let t_old = t0 + MAX_AGE + Duration::from_millis(1);
    assert!(
        admitted.valid_through.load(Relaxed) > clock.micros(t_old),
        "valid_through must reflect live deadlines, not retired pool deadlines"
    );
    admitted.refresh(&clock, t_old);
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        EXISTING,
        "a join takes the retired deadlines out, and a refresh at one of them ends no live one"
    );

    let t2 = t1 + MAX_AGE + Duration::from_secs(1);
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t2);
    }
    monitor.flush_pushed_for_test();
    let s2 = monitor.load_snapshot();
    admitted.reported(&s2, &clock, t2);
    admitted.swept(&clock, t2);

    drop(list_rejoin);
    admitted.staffed(&lim_b, 0, (&empty, &[], None), None, &clock, t2);
    let t3 = t2 + Duration::from_secs(1);
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t3);
    }
    monitor.flush_pushed_for_test();
    let s3 = monitor.load_snapshot();
    let list_rejoin2: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    admitted.staffed(
        &lim_a,
        0,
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
async fn a_live_expiry_beside_a_retired_batch_meets_no_retired_deadline() {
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

    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "batch-a"), (1, "batch-b"), (2, "batch-c")] {
        let rule = expiring_queued_rule(&mut admitted, 5.0);
        admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [idx]);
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
        0,
        (&list_a, &*ids_a, None),
        Some(&snapshot),
        &clock,
        t2,
    );
    admitted.staffed(
        &lim_b,
        0,
        (&list_b, &*ids_b, None),
        Some(&snapshot),
        &clock,
        t2,
    );
    admitted.reported(&snapshot, &clock, t2);

    drop(list_a);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim_c, 0, (&empty, &[], None), None, &clock, t2);
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        2,
        "the join must take the retired deadlines out, so that no request drains them"
    );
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
        1,
        "refreshing a live expiry must take that deadline out and no other"
    );

    admitted.refresh(&clock, t1 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(admitted.kept.lock().expiries.len(), 1);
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
        0,
        "the second live expiry must leave no deadline"
    );

    admitted.swept(&clock, t2 + MAX_AGE + Duration::from_millis(10));
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        0,
        "sweep must add no deadline of a worker whose value ended"
    );
}

/// A queue depth, the value `brief` and the value `held` of [`QueuedSample`].
struct SignalSample(i32, f64);

impl LoadRecord for SignalSample {
    fn age(&self) -> Duration {
        Duration::ZERO
    }
    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }
    fn fields(&self) -> SchedulerLoadSnapshot {
        let stated = |name: &str, value| NamedValue {
            name: name.into(),
            unit: "tokens".into(),
            value,
            age_ms: None,
        };
        SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            num_waiting_reqs: self.0,
            values: vec![stated("brief", self.1), stated("held", 0.0)],
            ..Default::default()
        }
    }
    fn values_sent(&self) -> usize {
        2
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

    let brief_col = SignalColumn::new("brief", "tokens", 0, Some(2_000));
    let held_col = SignalColumn::new("held", "tokens", 1, u32::try_from(MAX_AGE.as_millis()).ok());
    let mut admitted = Admitted::new(2);
    admitted.name_signals(&[brief_col.clone(), held_col.clone()]);
    let signal_rule = LoadLimitRule {
        signals: [(brief_col, 1.0)].into_iter().collect(),
        ..load_limit(&[], 10.0, None)
    };
    let queued_rule = LoadLimitRule {
        signals: [(held_col, 1.0)].into_iter().collect(),
        ..load_limit(&[(QUEUED, 1.0)], 10.0, None)
    };
    admitted.admit(
        "mixed",
        (i32::MIN, -1),
        vec![queued_rule, signal_rule],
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
    admitted.staffed(&lim_a, 0, (&list_a, &*ids_a, None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &*ids_b, None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    assert_eq!(counts(&admitted), [16, 16, 1]);
    assert_eq!(admitted.kept.lock().expiries.len(), FLEET + 1);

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
        "promoted later deadline must fire on incremental publication"
    );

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
        "sweep-promoted later deadline must fire on incremental publication"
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

    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("follower", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let lim = admitted.load_limits(0, MODEL).expect("admission");
    let list: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim, 0, (&list, &*ids, None), Some(&s0), &clock, t0);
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

#[test]
fn sweep_preserves_pinned_rank_sender_over_wide_binding() {
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let mut live_lists = Vec::new();
    let mut ids = Vec::new();
    for i in 0..32 {
        let url = format!("http://sweep-pin-{i}:8000");
        let wide = ranked(&url, None, Some(4));
        let pinned2 = ranked(&url, Some(2), None);
        let id = worker_id(&*wide);
        let l_wide: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
        let l_pin: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pinned2)]);
        admitted.staffed(&lim_a, 0, (&l_wide, &[id], None), None, &clock, now);
        admitted.staffed(&lim_b, 0, (&l_pin, &[id], None), None, &clock, now);
        live_lists.push((l_wide, l_pin));
        ids.push(id);
    }

    admitted.swept(&clock, now + Duration::from_secs(1));
    for id in ids {
        let member_b = admitted
            .member_of(&lim_b, 0, (id, 2))
            .expect("sweep must keep pinned rank 2 owner over wide binding");
        assert!(admitted.member_of(&lim_a, 0, (id, 0)).is_some());
        admitted.sent(
            id,
            2,
            Part {
                tokens: 1,
                uncached: 0,
                output: 0,
            },
        );
        assert_eq!(member_b.load.sent.requests.load(Relaxed), 1);
    }
    drop(live_lists);
}

#[test]
fn members_state_normalizes_to_empty_and_staffed() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pool",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("pool");
    let clock = DecisionClock::new();
    let now = Instant::now();

    assert_eq!(limits.members[0].load(Relaxed), 0);
    assert!(!limits.unstaffed());

    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&limits, 0, (&empty, &[], None), None, &clock, now);
    assert_eq!(limits.members[0].load(Relaxed), 1);
    assert!(limits.unstaffed());

    let list_a: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|i| ready_worker(&format!("http://mem-a-{i}:8000"), MODEL))
        .collect();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    let list_b: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|i| ready_worker(&format!("http://mem-b-{i}:8000"), MODEL))
        .collect();
    let ids_b: Vec<_> = list_b.iter().map(|w| worker_id(&**w)).collect();

    admitted.staffed(&limits, 0, (&list_a, &*ids_a, None), None, &clock, now);
    admitted.staffed(&limits, 0, (&list_b, &*ids_b, None), None, &clock, now);
    let after_join = limits.members[0].load(Relaxed);

    admitted.swept(&clock, now + Duration::from_secs(1));
    let after_sweep = limits.members[0].load(Relaxed);
    assert_eq!(after_join, after_sweep);
    assert_eq!(after_join, 2);
    assert!(!limits.unstaffed());
}

#[test]
fn load_limits_indexes_models_past_inline_scan_threshold() {
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let clock = DecisionClock::new();
    let now = Instant::now();
    let mut created = Vec::new();
    for adm in 0..2 {
        for m in 0..=super::SMALL_ROOMS {
            let model = format!("indexed-model-{adm}-{m}");
            let lim = admitted.load_limits(adm, &model).expect("load limits");
            created.push((adm, model, lim));
        }
        let rooms = admitted.admissions[adm].rooms.load();
        assert!(matches!(&**rooms, super::KnownRooms::Map(_)));
    }
    assert_eq!(created.len(), 2 * (super::SMALL_ROOMS + 1));

    let mut lists = Vec::new();
    for (i, (adm, model, lim)) in created.iter().enumerate() {
        let again = admitted.load_limits(*adm, model).expect("cached limits");
        assert!(Arc::ptr_eq(lim, &again));
        let worker = ready_worker(&format!("http://idx-w-{i}:8000"), model);
        let id = worker_id(&*worker);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker]);
        admitted.staffed(lim, 0, (&list, &[id], None), None, &clock, now);
        lists.push((list, id));
    }

    admitted.swept(&clock, now + Duration::from_secs(1));
    for ((_, _, lim), (_, id)) in created.iter().zip(&lists) {
        assert!(admitted.member_of(lim, 0, (*id, 0)).is_some());
        assert_eq!(lim.members[0].load(Relaxed), 2);
    }
    {
        let kept = admitted.kept.lock();
        assert_eq!(kept.known_by_number.len(), created.len());
        for (adm, model, lim) in &created {
            let idx = kept.known_by_number[&lim.number()];
            assert!(Arc::ptr_eq(&kept.known[idx].load_limits, lim));
            let published = admitted.admissions[*adm].rooms.load();
            assert!(Arc::ptr_eq(
                published.get(model.as_str()).expect("published room"),
                lim
            ));
        }
    }
    drop(lists);
}

#[test]
fn overlapping_wide_and_pinned_ranks_notify_both_admissions_for_unbooked_and_booked_sends() {
    for pinned_first in [false, true] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(2);
        for (idx, name) in [(0, "adm-wide"), (1, "adm-pin")] {
            admitted.admit(
                name,
                (i32::MIN, -1),
                vec![load_limit(
                    &[(CostTerm::SentRequests, 1.0)],
                    3.0,
                    Some(&tally),
                )],
                COUNT_ONLY,
                [idx],
            );
        }
        let lim_wide = admitted.load_limits(0, MODEL).expect("adm-wide");
        let lim_pin = admitted.load_limits(1, "model-pin").expect("adm-pin");
        let clock = DecisionClock::new();
        let now = Instant::now();
        let url = format!("http://overlap-rank-{pinned_first}:8000");
        let wide = ranked(&url, None, Some(4));
        let pinned2 = ranked(&url, Some(2), None);
        let id = worker_id(&*wide);
        let l_wide: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
        let l_pin: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pinned2)]);
        if pinned_first {
            admitted.staffed(&lim_pin, 0, (&l_pin, &[id], None), None, &clock, now);
            admitted.staffed(&lim_wide, 0, (&l_wide, &[id], None), None, &clock, now);
        } else {
            admitted.staffed(&lim_wide, 0, (&l_wide, &[id], None), None, &clock, now);
            admitted.staffed(&lim_pin, 0, (&l_pin, &[id], None), None, &clock, now);
        }

        let member_wide = admitted
            .member_of(&lim_wide, 0, (id, 2))
            .expect("wide admission must remain reachable at overlapped rank 2");
        let member_pin = admitted
            .member_of(&lim_pin, 0, (id, 2))
            .expect("pinned admission must remain reachable at rank 2");
        assert!(lim_wide.open() && lim_pin.open());

        let part = Part {
            tokens: 1,
            uncached: 0,
            output: 0,
        };
        let target = Target {
            id,
            dp_rank: 2,
            ..Target::default()
        };
        let dispatch = |seed: u64| {
            let lease = Lease {
                issued_micros: clock.micros(now),
                id: LeaseId(seed),
                ..Lease::default()
            };
            tally.dispatched(&lease, &target, Side::Single, 0, || true);
        };

        // 1. Booked send under pinned admission must also credit wide admission live.
        let key_pin = Key::Seed(11);
        assert!(admitted.record(key_pin, &lim_pin, part, FIRST, &target));
        dispatch(1);
        assert!(admitted.sent_booked((0, key_pin), FIRST, (id, 2), (part, None)));
        assert_eq!(member_pin.load.sent.requests.load(Relaxed), 1);
        assert_eq!(
            member_wide.load.sent.requests.load(Relaxed),
            1,
            "pinned_first={pinned_first}: booked send on pinned must credit wide admission"
        );

        // 2. Booked send under wide admission must also credit pinned admission live.
        let key_wide = Key::Seed(12);
        assert!(admitted.record(key_wide, &lim_wide, part, FIRST, &target));
        dispatch(2);
        assert!(admitted.sent_booked((0, key_wide), FIRST, (id, 2), (part, None)));
        assert_eq!(member_wide.load.sent.requests.load(Relaxed), 2);
        assert_eq!(
            member_pin.load.sent.requests.load(Relaxed),
            2,
            "pinned_first={pinned_first}: booked send on wide must credit pinned admission"
        );
        assert!(lim_wide.open() && lim_pin.open());

        // 3. Unbooked third send hits ceiling 3 on both admissions before any sweep.
        dispatch(3);
        admitted.sent(id, 2, part);
        assert_eq!(member_pin.load.sent.requests.load(Relaxed), 3);
        assert_eq!(member_wide.load.sent.requests.load(Relaxed), 3);
        assert!(
            !lim_wide.open() && !lim_pin.open(),
            "pinned_first={pinned_first}: both admissions must close at ceiling before sweep"
        );

        // After sweep, LoadLimitRule::part keeps both admissions at ceiling 3 without drift.
        admitted.swept(&clock, now + Duration::from_secs(1));
        assert_eq!(member_wide.load.stated[0].read(), ((3.0, 3.0), 3.0));
        assert_eq!(member_pin.load.stated[0].read(), ((3.0, 3.0), 3.0));
        assert_eq!(member_wide.load.sent.requests.load(Relaxed), 0);
        assert_eq!(member_pin.load.sent.requests.load(Relaxed), 0);
        assert!(
            !lim_wide.open() && !lim_pin.open(),
            "pinned_first={pinned_first}: both admissions must stay closed after sweep"
        );

        // With another pinned rank (3) still overlapping, dropping rank 2 keeps wide memberships > 1
        // so booked sends under wide at rank 3 still notify rank 3's pinned member.
        let pinned3 = ranked(&url, Some(3), None);
        let l_pin3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pinned3)]);
        admitted.staffed(&lim_pin, 0, (&l_pin3, &[id], None), None, &clock, now);
        let member_pin3 = admitted
            .member_of(&lim_pin, 0, (id, 3))
            .expect("pinned admission must be reachable at rank 3");

        // Dropping rank 2 restores wide alone at rank 2 while rank 3 stays overlapped.
        drop(l_pin);
        admitted.swept(&clock, now + Duration::from_secs(2));
        assert!(admitted.member_of(&lim_pin, 0, (id, 2)).is_none());
        let wide_only = admitted
            .member_of(&lim_wide, 0, (id, 2))
            .expect("wide must keep rank 2 after pinned leaves");
        let target3 = Target {
            id,
            dp_rank: 3,
            ..Target::default()
        };
        let key_wide3 = Key::Seed(13);
        assert!(admitted.record(key_wide3, &lim_wide, part, FIRST, &target3));
        assert!(admitted.sent_booked((0, key_wide3), FIRST, (id, 3), (part, None)));
        assert_eq!(
            member_pin3.load.sent.requests.load(Relaxed),
            1,
            "pinned_first={pinned_first}: surviving pin at rank 3 must still see wide booked sends"
        );
        admitted.sent(id, 2, part);
        assert_eq!(wide_only.load.sent.requests.load(Relaxed), 2);
        drop(l_pin3);
        admitted.swept(&clock, now + Duration::from_secs(3));
        assert!(admitted.member_of(&lim_pin, 0, (id, 3)).is_none());
        assert_eq!(wide_only.memberships((id, 2)), 1);
        drop(l_wide);
    }

    // Same admission holding both wide and pinned preserves pinned lookup precedence.
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "same",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("same");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let url = "http://same-adm-overlap:8000";
    let wide = ranked(url, None, Some(4));
    let pinned2 = ranked(url, Some(2), None);
    let id = worker_id(&*wide);
    let l_wide: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
    let l_pin: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pinned2)]);
    admitted.staffed(&lim, 0, (&l_wide, &[id], None), None, &clock, now);
    admitted.staffed(&lim, 0, (&l_pin, &[id], None), None, &clock, now);
    assert_eq!(
        admitted.member_of(&lim, 0, (id, 2)).expect("pinned").worker,
        (id, 2, 1)
    );
    admitted.swept(&clock, now + Duration::from_secs(1));
    assert_eq!(
        admitted
            .member_of(&lim, 0, (id, 2))
            .expect("pinned after sweep")
            .worker,
        (id, 2, 1)
    );

    // Shrinking wide on rebind drops uncovered ranks while keeping pinned at rank 2.
    let narrow = ranked(url, None, Some(2));
    let l_narrow: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&narrow)]);
    admitted.staffed(&lim, 0, (&l_narrow, &[id], None), None, &clock, now);
    assert!(admitted.member_of(&lim, 0, (id, 3)).is_none());
    assert_eq!(
        admitted
            .member_of(&lim, 0, (id, 2))
            .expect("pinned survives wide shrink")
            .worker,
        (id, 2, 1)
    );
    drop((l_wide, l_narrow));
    admitted.swept(&clock, now + Duration::from_secs(2));
    assert!(admitted.member_of(&lim, 0, (id, 0)).is_none());
    assert_eq!(
        admitted
            .member_of(&lim, 0, (id, 2))
            .expect("pinned survives wide departure")
            .worker,
        (id, 2, 1)
    );
    drop(l_pin);
}

#[test]
fn senders_updates_incrementally_on_join_and_skips_unchanged_sweep() {
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let fleet: Arc<[Arc<dyn Worker>]> = (0..256)
        .map(|i| ready_worker(&format!("http://inc-fleet-{i}:8000"), MODEL))
        .collect();
    let fleet_ids: Vec<_> = fleet.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&fleet, &*fleet_ids, None), None, &clock, now);

    let before_sweep = admitted.senders.load_full();
    admitted.swept(&clock, now + Duration::from_secs(1));
    let after_sweep = admitted.senders.load_full();
    assert!(
        Arc::ptr_eq(&before_sweep, &after_sweep),
        "unchanged sweep must reuse published senders without rebuilding"
    );

    let extra: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://inc-extra:8000", "model-b")]);
    let extra_id = worker_id(&*extra[0]);
    admitted.staffed(&lim_b, 0, (&extra, &[extra_id], None), None, &clock, now);
    let after_join = admitted.senders.load_full();
    let shared = super::table::tests::shared_root_slots(&before_sweep, &after_join, Arc::ptr_eq);
    assert_eq!(
        shared, 63,
        "single-worker join must share 63 of 64 root slots with prior senders snapshot"
    );
    assert!(admitted.member_of(&lim_b, 0, (extra_id, 0)).is_some());
    assert!(admitted.member_of(&lim_a, 0, (fleet_ids[0], 0)).is_some());

    drop(extra);
    admitted.swept(&clock, now + Duration::from_secs(2));
    let after_leave = admitted.senders.load_full();
    let shared_leave =
        super::table::tests::shared_root_slots(&after_join, &after_leave, Arc::ptr_eq);
    assert_eq!(
        shared_leave, 63,
        "single-worker departure must share 63 of 64 root slots with prior senders snapshot"
    );
    assert!(admitted.member_of(&lim_b, 0, (extra_id, 0)).is_none());
    drop(fleet);
}

type JoinStep = Box<dyn Fn(&dyn Worker)>;

thread_local! {
    static AT_THE_JOIN: RefCell<Option<JoinStep>> = const { RefCell::new(None) };
    static SENDER_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn run_the_join_step(reads_if: bool, worker: &dyn Worker) {
    if reads_if {
        AT_THE_JOIN.with(|slot| {
            if let Some(step) = slot.borrow().as_ref() {
                step(worker);
            }
        });
    }
}

pub(super) fn count_sender_probe() {
    SENDER_PROBES.with(|count| count.set(count.get() + 1));
}

struct JoinHookGuard;

impl Drop for JoinHookGuard {
    fn drop(&mut self) {
        AT_THE_JOIN.with(|slot| *slot.borrow_mut() = None);
    }
}

fn on_join_runtime_state(step: impl Fn(&dyn Worker) + 'static) -> JoinHookGuard {
    AT_THE_JOIN.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
    JoinHookGuard
}

fn sender_probes(f: impl FnOnce()) -> usize {
    SENDER_PROBES.with(|count| count.set(0));
    f();
    SENDER_PROBES.with(std::cell::Cell::get)
}

#[test]
fn unwind_during_staffed_does_not_publish_uncounted_rebound_membership() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "live",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("live");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let a1 = ready_worker("http://unwind-a:8000", MODEL);
    let id_a = worker_id(&*a1);
    let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
    admitted.staffed(&lim, 0, (&l_a1, &[id_a], None), None, &clock, now);
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(false)
    );

    let a2 = ready_worker("http://unwind-a:8000", MODEL);
    let b = ready_worker("http://unwind-b:8000", MODEL);
    let id_b = worker_id(&*b);
    let l_ab: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2), Arc::clone(&b)]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|worker| {
            assert_ne!(
                worker.url(),
                "http://unwind-b:8000",
                "simulated runtime_state panic on B"
            );
        });
        admitted.staffed(&lim, 0, (&l_ab, &[id_a, id_b], None), None, &clock, now);
    }));
    assert!(result.is_err(), "worker B runtime_state panic must unwind");

    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        None,
        "unwind during staffed must not publish A's uncounted rebound membership as overloaded"
    );

    admitted.swept(&clock, now + Duration::from_secs(1));
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(false),
        "next sweep must reconcile A back to its standing list, publish senders, and restate it"
    );
    assert!(admitted.member_of(&lim, 0, (id_b, 0)).is_none());
    assert!(admitted
        .kept
        .lock()
        .workers
        .get(&(id_a, 0))
        .expect("A restored")
        .holds(&a1));

    drop(l_a1);
    admitted.swept(&clock, now + Duration::from_secs(2));
    assert!(admitted.senders.load().is_empty());
}

#[test]
fn unwind_during_staffed_retains_dirty_key_when_replaced_object_stays_named() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "live",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("live");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let a2 = ready_worker("http://unwind-a:8000", MODEL);
    let id_a = worker_id(&*a2);
    let l_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
    admitted.staffed(&lim, 0, (&l_a2, &[id_a], None), None, &clock, now);

    let a1 = ready_worker("http://unwind-a:8000", MODEL);
    let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
    admitted.staffed(&lim, 0, (&l_a1, &[id_a], None), None, &clock, now);
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(false)
    );

    let b = ready_worker("http://unwind-b:8000", MODEL);
    let id_b = worker_id(&*b);
    let l_ab: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2), Arc::clone(&b)]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|worker| {
            assert_ne!(
                worker.url(),
                "http://unwind-b:8000",
                "simulated runtime_state panic on B"
            );
        });
        admitted.staffed(&lim, 0, (&l_ab, &[id_a, id_b], None), None, &clock, now);
    }));
    assert!(result.is_err(), "worker B runtime_state panic must unwind");

    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        None,
        "unwind must not publish A2's uncounted membership before restate"
    );

    admitted.swept(&clock, now + Duration::from_secs(1));
    assert!(
        admitted
            .kept
            .lock()
            .workers
            .get(&(id_a, 0))
            .expect("A stays bound to A2")
            .holds(&a2),
        "sweep must keep A2 bound while its earlier list l_a2 remains alive"
    );
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(false),
        "sweep must publish A2 via the retained dirty key without rebinding A"
    );
    assert!(admitted.member_of(&lim, 0, (id_b, 0)).is_none());

    drop(l_a1);
    drop(l_a2);
    admitted.swept(&clock, now + Duration::from_secs(2));
    assert!(admitted.senders.load().is_empty());
}

#[test]
fn batched_pinned_rank_removals_update_wide_overlap_in_linear_probes() {
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-wide"), (1, "adm-pin")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_wide = admitted.load_limits(0, MODEL).expect("adm-wide");
    let lim_pin = admitted.load_limits(1, "model-pin").expect("adm-pin");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let url = "http://batch-pins:8000";
    let wide = ranked(url, None, Some(64));
    let id = worker_id(&*wide);
    let l_wide: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
    admitted.staffed(&lim_wide, 0, (&l_wide, &[id], None), None, &clock, now);

    let pins_rest: Arc<[Arc<dyn Worker>]> = (1..63).map(|r| ranked(url, Some(r), None)).collect();
    let rest_ids = vec![id; 62];
    admitted.staffed(
        &lim_pin,
        0,
        (&pins_rest, &rest_ids, None),
        None,
        &clock,
        now,
    );
    let pin63: Arc<[Arc<dyn Worker>]> = Arc::from([ranked(url, Some(63), None)]);
    admitted.staffed(&lim_pin, 0, (&pin63, &[id], None), None, &clock, now);
    assert_eq!(admitted.kept.lock().workers[&(id, 0)].overlapped, 63);
    let member_pin63 = admitted
        .member_of(&lim_pin, 0, (id, 63))
        .expect("pinned rank 63");

    drop(pins_rest);
    let probes = sender_probes(|| {
        admitted.swept(&clock, now + Duration::from_secs(1));
    });
    assert!(
        probes <= 4 * 62,
        "batched removal of 62 pins must stay linear in dirty keys, got {probes} probes"
    );
    assert_eq!(admitted.kept.lock().workers[&(id, 0)].overlapped, 1);

    let part = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let target63 = Target {
        id,
        dp_rank: 63,
        ..Target::default()
    };
    let key = Key::Seed(99);
    assert!(admitted.record(key, &lim_wide, part, FIRST, &target63));
    assert!(admitted.sent_booked((0, key), FIRST, (id, 63), (part, None)));
    assert_eq!(
        member_pin63.load.sent.requests.load(Relaxed),
        1,
        "surviving pin 63 must still receive booked sends after batched removal of ranks 1..63"
    );

    drop(pin63);
    let probes_last = sender_probes(|| {
        admitted.swept(&clock, now + Duration::from_secs(2));
    });
    assert!(
        probes_last <= 4,
        "removing the final pin must not rescan all 64 wide ranks, got {probes_last} probes"
    );
    assert_eq!(admitted.kept.lock().workers[&(id, 0)].overlapped, 0);
    assert!(admitted.member_of(&lim_pin, 0, (id, 63)).is_none());
    let wide_only = admitted
        .member_of(&lim_wide, 0, (id, 63))
        .expect("wide survives at rank 63");
    assert_eq!(wide_only.memberships((id, 63)), 1);

    // Simultaneous wide rebind/shrink and pinned departure in one sweep stays consistent.
    let pin5: Arc<[Arc<dyn Worker>]> = Arc::from([ranked(url, Some(5), None)]);
    let pin2: Arc<[Arc<dyn Worker>]> = Arc::from([ranked(url, Some(2), None)]);
    admitted.staffed(&lim_pin, 0, (&pin5, &[id], None), None, &clock, now);
    admitted.staffed(&lim_pin, 0, (&pin2, &[id], None), None, &clock, now);
    assert_eq!(wide_only.memberships((id, 0)), 2);
    drop((l_wide, pin2));
    admitted.swept(&clock, now + Duration::from_secs(3));
    assert!(admitted.member_of(&lim_wide, 0, (id, 0)).is_none());
    assert!(admitted.member_of(&lim_pin, 0, (id, 2)).is_none());
    let pin5_only = admitted
        .member_of(&lim_pin, 0, (id, 5))
        .expect("pin 5 survives wide departure");
    assert_eq!(pin5_only.memberships((id, 5)), 1);
    drop(pin5);
    admitted.swept(&clock, now + Duration::from_secs(4));
    assert!(admitted.senders.load().is_empty());
}

#[test]
fn admission_prompt_size_needs_propagate_to_bound_phases() {
    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::view::Phase,
        stages::StageRegistry,
    };

    let stages = StageRegistry::builtin().holding_requests();
    let parse = |json: &str| {
        let document: PolicySpec = serde_json::from_str(json).expect("a policy spec");
        AppliedSpec::validate_in(&document, &stages, &[]).expect("a valid policy spec")
    };
    let sizes = |spec: &AppliedSpec| {
        let engine = spec.engine();
        (
            spec.needs().prompt_size,
            engine.needs_for_phase(Phase::Single).prompt_size,
            engine.needs_for_phase(Phase::Prefill).prompt_size,
            engine.needs_for_phase(Phase::Decode).prompt_size,
        )
    };

    let pair_prefill_uncached = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"prefill":[{"limit":60,"metrics":[{"name":"sent.uncached_tokens"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"size":4,"timeout_ms":60000}]}}},
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
    );
    assert_eq!(
        sizes(&pair_prefill_uncached),
        (true, false, true, true),
        "prefill sent.uncached_tokens needs prompt size on pair phases"
    );

    let pair_decode_uncached = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"decode":[{"limit":60,"metrics":[{"name":"sent.uncached_tokens"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"size":4,"timeout_ms":60000}]}}},
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
    );
    assert_eq!(
        sizes(&pair_decode_uncached),
        (true, false, true, true),
        "decode sent.uncached_tokens needs prompt size on pair phases"
    );

    let pair_rate_limit_tokens = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"rate_limits":[{"by":"admission","tokens_per_minute":1000,"mode":"enforce"}]}},
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
    );
    assert_eq!(
        sizes(&pair_rate_limit_tokens),
        (true, false, true, true),
        "token rate limits need prompt size on pair phases"
    );

    for (order, metric, expected) in [
        ("smallest-first", "sent.requests", (true, false, true, true)),
        ("first-fit", "sent.tokens", (true, false, true, true)),
        ("best-fit", "sent.tokens", (true, false, true, true)),
        ("first-fit", "sent.requests", (false, false, false, false)),
        ("best-fit", "sent.requests", (false, false, false, false)),
    ] {
        let pair_ordered = parse(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "admissions":{{"gate":{{"load_limits":{{"decode":[{{"limit":1,"metrics":[{{"name":"{metric}"}}]}}]}},
                    "scheduler":{{"retry_after_s":{{"min":1,"max":5}},
                        "queues":[{{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"{order}"}}]}}}}}},
                "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"admission":"gate"}}]}}"#
        ));
        assert_eq!(
            sizes(&pair_ordered),
            expected,
            "{order} with {metric} on pd-pair"
        );
    }

    let pair_matched_second = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"headers":["x-tier"]},
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
            "bindings":[
                {"match":{"model":"*","header":{"name":"x-tier","values":["vip"]}},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}
            ]}"#,
    );
    assert_eq!(
        sizes(&pair_matched_second),
        (true, false, true, true),
        "request-matched binding ahead of an admitted pair binding keeps pair prompt_size"
    );

    let pair_fifo = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"size":4,"timeout_ms":60000,"order":"fifo"}]}}},
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
    );
    assert_eq!(
        sizes(&pair_fifo),
        (false, false, false, false),
        "fifo with sent.requests needs no prompt size"
    );

    let pair_unscheduled = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]}}},
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
    );
    assert_eq!(
        sizes(&pair_unscheduled),
        (false, false, false, false),
        "an unscheduled load limit holds nothing and needs no prompt size"
    );

    let quiet_pair_over_sized_single = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
            "bindings":[
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                {"match":{"model":"*"},"profile":"p","admission":"gate"}
            ]}"#,
    );
    assert_eq!(
        sizes(&quiet_pair_over_sized_single),
        (true, true, false, false),
        "a single-only sized admission behind a catch-all pd-pair binding leaves pair phases unsized"
    );

    let quiet_pair_over_matched_sized_single = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"headers":["x-tier"]},
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
            "bindings":[
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                {"match":{"model":"*","header":{"name":"x-tier","values":["vip"]}},"profile":"p","admission":"gate"}
            ]}"#,
    );
    assert_eq!(
        sizes(&quiet_pair_over_matched_sized_single),
        (true, true, false, false),
        "request-matched single admission behind an unconditional wildcard pair leaves pair phases unsized"
    );

    let conditional_then_quiet_pair_over_sized_single = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"headers":["x-tier"]},
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
            "bindings":[
                {"match":{"model":"*","header":{"name":"x-tier","values":["vip"]}},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                {"match":{"model":"*"},"profile":"p","admission":"gate"}
            ]}"#,
    );
    assert_eq!(
        sizes(&conditional_then_quiet_pair_over_sized_single),
        (true, true, false, false),
        "fallthrough past a conditional pair stops at the unconditional wildcard pair"
    );

    let quiet_pair_over_matched_sized_pair = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"headers":["x-tier"]},
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
            "bindings":[
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                {"match":{"model":"*","header":{"name":"x-tier","values":["vip"]}},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}
            ]}"#,
    );
    assert_eq!(
        sizes(&quiet_pair_over_matched_sized_pair),
        (true, false, false, false),
        "request-matched pair admission behind an unconditional wildcard pair leaves pair phases unsized"
    );
}

#[test]
fn request_room_rejects_oversized_request_during_restate_window() {
    use std::sync::{atomic::Ordering::SeqCst, Barrier};

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let sent = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: None,
        report_delay_ms: Some(0),
        ..SentSettings::default()
    }));
    let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&sent));
    rule.request_terms = super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("cap", (1, 0), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let worker = ready_worker("http://w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);

    let part = Part {
        tokens: 600,
        uncached: 0,
        output: 0,
    };
    let since = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    since.sent(part, 0);

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let entered_bg = Arc::clone(&entered);
    let release_bg = Arc::clone(&release);
    let admitted_bg = Arc::clone(&admitted);
    let worker_bg = Arc::clone(&worker);
    let handle = thread::spawn(move || {
        let snap = LoadSnapshot::from_loads_for_test(vec![(
            worker_bg.url().to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        )]);
        look::at_the_look(move || {
            entered_bg.wait();
            release_bg.wait();
        });
        admitted_bg.reported(&snap, &clock, t0 + Duration::from_millis(1));
    });

    entered.wait();
    assert_eq!(since.load.restating.load(SeqCst) & 1, 1);
    let verdicts = admitted.verdicts(&lim, None).for_request(500, 0);
    let overloaded = verdicts.overloaded(Role::Single, (id, 0));
    release.wait();
    handle.join().expect("restate thread");

    assert_eq!(
        overloaded,
        Some(true),
        "worker with 600 live tokens must refuse 500-token request during restate window"
    );
}

#[test]
fn sizes_prefill_sends_distinguishes_shared_prefill_tallies_from_pair_only_sizing() {
    use crate::{
        document::{AppliedSpec, Needs, PolicySpec},
        engine::framework::{Scorer, TieBand},
        stages::{Lifecycle, StageRegistry},
        tracking::{EventKind, EventSet},
    };

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .stating_tenants()
        .naming_profiles();
    let parse = |json: &str| {
        let document: PolicySpec = serde_json::from_str(json).expect("valid policy spec");
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec validates")
    };

    for (label, json, expected) in [
        (
            "prefill sent.tokens enforced",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"load_limits":{"prefill":[{"limit":10,"metrics":[{"name":"sent.tokens"}]}]},
                    "scheduler":{"retry_after_s":{"min":1,"max":5},
                        "queues":[{"size":4,"timeout_ms":60000}]}}},
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            true,
        ),
        (
            "prefill sent.tokens unscheduled",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"load_limits":{"prefill":[{"limit":10,"metrics":[{"name":"sent.tokens"}]}]}}},
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            true,
        ),
        (
            "prefill sent.uncached_tokens",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"load_limits":{"prefill":[{"limit":60,"metrics":[{"name":"sent.uncached_tokens"}]}]},
                    "scheduler":{"retry_after_s":{"min":1,"max":5},
                        "queues":[{"size":4,"timeout_ms":60000}]}}},
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            true,
        ),
        (
            "prefill least-cost sent.tokens",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{
                    "scored":{"filter":["healthy"],"score":[{"least-cost":{"terms":{"sent.tokens":1.0}}}],"pick":"best"},
                    "p":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"scored","decode":"p"}},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            true,
        ),
        (
            "prefill has-room sent.tokens",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{
                    "hr":{"filter":["healthy",{"has-room":{"used":{"sent.tokens":1.0},"capacity_per_worker":1000}}],"pick":"round-robin"},
                    "p":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"hr","decode":"p"}},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            true,
        ),
        (
            "prefill override allowed with sent.tokens profile",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{
                    "scored":{"filter":["healthy"],"score":[{"least-cost":{"terms":{"sent.tokens":1.0}}}],"pick":"best"},
                    "p":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"override":"allowed"},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            true,
        ),
        (
            "decode sent.tokens",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"load_limits":{"decode":[{"limit":10,"metrics":[{"name":"sent.tokens"}]}]},
                    "scheduler":{"retry_after_s":{"min":1,"max":5},
                        "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"first-fit"}]}}},
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            false,
        ),
        (
            "decode sent.uncached_tokens",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"load_limits":{"decode":[{"limit":60,"metrics":[{"name":"sent.uncached_tokens"}]}]},
                    "scheduler":{"retry_after_s":{"min":1,"max":5},
                        "queues":[{"size":4,"timeout_ms":60000}]}}},
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            false,
        ),
        (
            "prefill smallest-first over sent.requests",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"load_limits":{"prefill":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                    "scheduler":{"retry_after_s":{"min":1,"max":5},
                        "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            false,
        ),
        (
            "pair token rate limit",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"rate_limits":[{"by":"admission","tokens_per_minute":1000}]}},
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            false,
        ),
        (
            "prefill prefix-affinity with least-cost sent.requests",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{
                    "ca":{"filter":["healthy"],"score":[
                        {"prefix-affinity":{"source":"predictor","threshold":0.5}},
                        {"least-cost":{"terms":{"sent.requests":1.0}}}
                    ],"pick":"best"},
                    "p":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"ca","decode":"p"}},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            false,
        ),
        (
            "prefill has-room request.prompt_tokens and sent.requests",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{
                    "hr":{"filter":["healthy",{"has-room":{"used":{"request.prompt_tokens":1.0,"sent.requests":1.0},"capacity_per_worker":1000}}],"pick":"round-robin"},
                    "p":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"hr","decode":"p"}},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            false,
        ),
        (
            "unreachable prefill sent.tokens behind unconditional wildcard pair",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "view":{"headers":["x-tier"]},
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"load_limits":{"prefill":[{"limit":10,"metrics":[{"name":"sent.tokens"}]}]},
                    "scheduler":{"retry_after_s":{"min":1,"max":5},
                        "queues":[{"size":4,"timeout_ms":60000}]}}},
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                    {"match":{"model":"*","header":{"name":"x-tier","values":["vip"]}},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}
                ]}"#,
            false,
        ),
        (
            "conditional wildcard pair falls through to prefill sent.tokens",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "view":{"headers":["x-tier"]},
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                "admissions":{"gate":{"load_limits":{"prefill":[{"limit":10,"metrics":[{"name":"sent.tokens"}]}]},
                    "scheduler":{"retry_after_s":{"min":1,"max":5},
                        "queues":[{"size":4,"timeout_ms":60000}]}}},
                "bindings":[
                    {"match":{"model":"*","header":{"name":"x-tier","values":["vip"]}},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}
                ]}"#,
            true,
        ),
        (
            "prefill bucket parameterized",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{
                    "bucketed":{"filter":["healthy"],"score":[{"bucket":{"abs_threshold":64,"rel_threshold":1.5,"adjust_interval_s":60}}],"pick":"best"},
                    "p":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"bucketed","decode":"p"}},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            true,
        ),
        (
            "prefill bucket bare",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{
                    "bucketed":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
                    "p":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"bucketed","decode":"p"}},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            true,
        ),
        (
            "decode bucket only",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                "profiles":{
                    "bucketed":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
                    "p":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"bucketed"}},
                    {"match":{"model":"*"},"profile":"p"}
                ]}"#,
            false,
        ),
    ] {
        assert_eq!(
            parse(json).engine().sizes_prefill_sends(),
            expected,
            "{label}"
        );
    }

    #[derive(Debug)]
    struct LeaseSizedScorer {
        name: &'static str,
        hears_lease: bool,
    }
    impl Lifecycle for LeaseSizedScorer {
        fn hears(&self) -> EventSet {
            if self.hears_lease {
                EventSet::NONE.with(EventKind::Issued)
            } else {
                EventSet::NONE
            }
        }
    }
    impl Scorer for LeaseSizedScorer {
        fn name(&self) -> &'static str {
            self.name
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }

        fn needs(&self) -> Needs {
            Needs {
                prompt_size: true,
                ..Needs::default()
            }
        }
    }

    let mut host_catalog = StageRegistry::builtin();
    host_catalog
        .scorer("hears_sized", || {
            Box::new(LeaseSizedScorer {
                name: "hears_sized",
                hears_lease: true,
            })
        })
        .expect("free scorer name");
    host_catalog
        .scorer("quiet_sized", || {
            Box::new(LeaseSizedScorer {
                name: "quiet_sized",
                hears_lease: false,
            })
        })
        .expect("free scorer name");
    for (label, scorer_name, expected) in [
        (
            "host scorer hearing lease with prompt_size",
            "hears_sized",
            true,
        ),
        (
            "host scorer with prompt_size and no lease events",
            "quiet_sized",
            false,
        ),
    ] {
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "custom":{{"filter":["healthy"],"score":["{scorer_name}"],"pick":"best"}},
                    "p":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"custom","decode":"p"}}}},
                    {{"match":{{"model":"*"}},"profile":"p"}}
                ]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
        let spec = AppliedSpec::validate_in(&document, &host_catalog, &[]).expect("spec validates");
        assert_eq!(spec.engine().sizes_prefill_sends(), expected, "{label}");
    }
}

#[test]
fn request_verdict_reads_published_room_without_live_worker_load_per_candidate() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
    rule.request_terms = super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("cap", (1, 0), vec![rule], COUNT_ONLY, [0]);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let workers: Vec<Arc<dyn Worker>> = (0..4)
        .map(|i| ready_worker(&format!("http://w{i}:8000"), MODEL))
        .collect();
    let ids: Vec<WorkerId> = workers.iter().map(|w| worker_id(&**w)).collect();
    let list: Arc<[Arc<dyn Worker>]> = Arc::from(workers.clone());
    admitted.staffed(&lim, 0, (&list, &ids, None), None, &clock, t0);

    let load_reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&load_reads);
    let _hook = load_panics::on_worker_load(move |_| {
        reads_hook.fetch_add(1, SeqCst);
    });
    let verdicts = admitted.verdicts(&lim, None).for_request(500, 0);
    for &id in &ids {
        assert_eq!(verdicts.overloaded(Role::Single, (id, 0)), Some(false));
    }
    assert_eq!(
        load_reads.load(SeqCst),
        0,
        "request verdict must not call worker.load() per candidate"
    );
    drop(_hook);

    for _ in 0..6 {
        workers[0].increment_load();
    }
    let verdicts = admitted.verdicts(&lim, None).for_request(500, 0);
    assert_eq!(
        verdicts.overloaded(Role::Single, (ids[0], 0)),
        Some(true),
        "6 in-flight * 100 + 500 >= 1000 must mark worker 0 overloaded via published room"
    );
    assert_eq!(verdicts.overloaded(Role::Single, (ids[1], 0)), Some(false));
    for _ in 0..6 {
        workers[0].decrement_load();
    }
    let verdicts = admitted.verdicts(&lim, None).for_request(500, 0);
    assert_eq!(
        verdicts.overloaded(Role::Single, (ids[0], 0)),
        Some(false),
        "decrementing in-flight load must reopen published room"
    );
}

#[test]
fn request_room_rejects_oversized_request_after_send_during_restate_window() {
    use std::sync::{atomic::Ordering::SeqCst, Barrier};

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let sent = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: None,
        report_delay_ms: Some(0),
        ..SentSettings::default()
    }));
    let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&sent));
    rule.request_terms = super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("cap", (1, 0), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let worker = ready_worker("http://w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);

    let since = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    assert_eq!(
        admitted
            .verdicts(&lim, None)
            .for_request(400, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "idle worker initially fits 400-token prompt"
    );

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let entered_bg = Arc::clone(&entered);
    let release_bg = Arc::clone(&release);
    let admitted_bg = Arc::clone(&admitted);
    let worker_bg = Arc::clone(&worker);
    let handle = thread::spawn(move || {
        let snap = LoadSnapshot::from_loads_for_test(vec![(
            worker_bg.url().to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        )]);
        look::at_the_look(move || {
            entered_bg.wait();
            release_bg.wait();
        });
        admitted_bg.reported(&snap, &clock, t0 + Duration::from_millis(1));
    });

    entered.wait();
    assert_eq!(since.load.restating.load(SeqCst) & 1, 1);
    since.sent(
        Part {
            tokens: 700,
            uncached: 0,
            output: 0,
        },
        0,
    );
    let overloaded_during = admitted
        .verdicts(&lim, None)
        .for_request(400, 0)
        .overloaded(Role::Single, (id, 0));
    release.wait();
    handle.join().expect("restate thread");

    assert_eq!(
        overloaded_during,
        Some(true),
        "700-token send during restate must invalidate room and reject 400-token prompt"
    );
    assert_eq!(
        admitted
            .verdicts(&lim, None)
            .for_request(400, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "after restate completes, 700 + 400 >= 1000 must remain rejected"
    );
    assert_eq!(
        admitted
            .verdicts(&lim, None)
            .for_request(200, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "after restate completes, fresh room must accept 200-token prompt"
    );
}

#[test]
fn equal_size_booking_conversion_recovers_double_counted_request_room_and_notifies_waiters() {
    let t0 = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule_tally = Arc::clone(&tally);
    let room = room_holding(
        measure::sizing(COUNT_ONLY),
        move |_| {
            let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&rule_tally));
            rule.request_terms = super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            vec![rule]
        },
        1,
    );
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], t0), t0);
    let tok = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let lease_of = |tokens, at| Lease {
        issued_micros: room.clock.micros(at),
        tokens,
        ..Lease::default()
    };

    assert!(room.pick(10, 0, tok(100)));
    let l0 = lease_of(100, t0);
    tally.dispatched(&l0, &target, Side::Single, 0, || true);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(10)),
        FIRST,
        (room.ids[0], 0),
        (tok(100), None),
    ));

    assert!(room.pick(1, 0, tok(300)));
    let l1 = lease_of(300, t0 + Duration::from_millis(1));
    tally.dispatched(&l1, &target, Side::Single, 0, || true);
    assert!(room.pick(2, 0, tok(100)));
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(300, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(true),
        "concurrent pick between dispatch credit and booking conversion double-counts 300 tokens"
    );

    let _ = room.admitted.takes_owed();
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(1)),
        FIRST,
        (room.ids[0], 0),
        (tok(300), None),
    ));
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(300, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false),
        "equal-size booking conversion must refresh room to 500 and accept 300-token prompt"
    );
    assert!(
        room.admitted.takes_owed(),
        "equal-size booking conversion that restores room must notify sized waiters"
    );

    let l2 = lease_of(100, t0 + Duration::from_millis(2));
    tally.dispatched(&l2, &target, Side::Single, 0, || true);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(2)),
        FIRST,
        (room.ids[0], 0),
        (tok(100), None),
    ));
    assert!(
        !room.admitted.takes_owed(),
        "equal-size conversion without room increase must not spuriously notify waiters"
    );
}

#[test]
fn recheck_unobservable_in_flight_adds_no_extra_worker_load_reads_for_request_rules() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use smg_worker::test_support::without_runtime_state;

    let measure = |with_request: bool| {
        let t0 = Instant::now();
        let clock = DecisionClock::new();
        let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
        if with_request {
            rule.request_terms = super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
        }
        let mut admitted = Admitted::new(1);
        admitted.admit("cap", (1, 0), vec![rule], COUNT_ONLY, [0]);
        let lim = admitted.load_limits(0, MODEL).expect("load limits");
        let worker = without_runtime_state(ready_worker("http://w0:8000", MODEL));
        let id = worker_id(&*worker);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);
        assert!(lim.needs_unobservable_recheck());

        for _ in 0..6 {
            worker.increment_load();
        }
        let reads = Arc::new(AtomicUsize::new(0));
        let reads_cb = Arc::clone(&reads);
        let _hook = load_panics::on_worker_load(move |_| {
            reads_cb.fetch_add(1, SeqCst);
        });
        let _ = admitted.recheck_unobservable_in_flight(&lim);
        let count_up = reads.swap(0, SeqCst);
        if with_request {
            assert_eq!(
                admitted
                    .verdicts(&lim, None)
                    .for_request(500, 0)
                    .overloaded(Role::Single, (id, 0)),
                Some(true),
                "recheck must publish updated room from the same validated sample"
            );
            assert_eq!(
                admitted
                    .verdicts(&lim, None)
                    .for_request(300, 0)
                    .overloaded(Role::Single, (id, 0)),
                Some(false),
                "600 + 300 < 1000 must still fit after recheck"
            );
        }

        for _ in 0..6 {
            worker.decrement_load();
        }
        let _ = admitted.recheck_unobservable_in_flight(&lim);
        let count_down = reads.load(SeqCst);
        if with_request {
            assert_eq!(
                admitted
                    .verdicts(&lim, None)
                    .for_request(500, 0)
                    .overloaded(Role::Single, (id, 0)),
                Some(false),
                "recheck after load drop must reopen published room"
            );
        }
        (count_up, count_down)
    };

    let (plain_up, plain_down) = measure(false);
    let (req_up, req_down) = measure(true);
    assert_eq!(
        req_up, plain_up,
        "request-reading candidate.in_flight rule must add zero extra worker.load() reads on recheck"
    );
    assert_eq!(
        req_down, plain_down,
        "request-reading candidate.in_flight rule must add zero extra worker.load() reads on load drop"
    );
}

#[test]
fn recheck_reads_over_inside_validated_generation_and_preserves_newly_valid_request_room() {
    use std::sync::atomic::Ordering::SeqCst;

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let mut rule = load_limit(&[(CostTerm::Load(LoadField::Running), 100.0)], 1000.0, None);
    rule.request_terms = super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("cap", (1, 0), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let worker = ready_worker("http://w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);

    let since = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    assert_ne!(
        since.load.over.load(SeqCst) & super::uncounted_bit(0),
        0,
        "rule begins uncounted before first load report arrives"
    );

    let admitted_cb = Arc::clone(&admitted);
    let url = worker.url().to_owned();
    at_the_room_step(move || {
        let mut rep = one_rank_load_reqs_only(0, 0.0, 0.0);
        rep.loads[0].num_running_reqs = 5;
        let snap = LoadSnapshot::from_loads_for_test(vec![(url, rep)]);
        admitted_cb.reported(&snap, &clock, t0 + Duration::from_millis(1));
    });
    let _ = since.rejudged();

    assert_eq!(
        admitted
            .verdicts(&lim, None)
            .for_request(600, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "recheck must not overwrite newly valid 500-token room with infinity"
    );
    assert_eq!(
        admitted
            .verdicts(&lim, None)
            .for_request(400, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "400-token prompt still fits remaining 500-token room"
    );
}

#[test]
fn concurrent_pick_between_sent_add_and_refreshed_room_still_notifies_sized_waiters() {
    let t0 = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule_tally = Arc::clone(&tally);
    let room: &'static Room = Box::leak(Box::new(room_holding(
        measure::sizing(COUNT_ONLY),
        move |_| {
            let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&rule_tally));
            rule.request_terms = super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            vec![rule]
        },
        1,
    )));
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], t0), t0);
    let tok = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let lease_of = |tokens, at| Lease {
        issued_micros: room.clock.micros(at),
        tokens,
        ..Lease::default()
    };

    assert!(room.pick(10, 0, tok(100)));
    let l0 = lease_of(100, t0);
    tally.dispatched(&l0, &target, Side::Single, 0, || true);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(10)),
        FIRST,
        (room.ids[0], 0),
        (tok(100), None),
    ));

    assert!(room.pick(1, 0, tok(300)));
    let l1 = lease_of(300, t0 + Duration::from_millis(1));
    tally.dispatched(&l1, &target, Side::Single, 0, || true);
    assert!(room.pick(2, 0, tok(100)));
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(300, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(true),
        "double-counted room 200 rejects 300-token prompt before conversion"
    );

    let _ = room.admitted.takes_owed();
    at_the_room_step(move || {
        assert!(room.pick(3, 0, tok(50)));
    });
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(1)),
        FIRST,
        (room.ids[0], 0),
        (tok(300), None),
    ));
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(300, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false),
        "room rises from 200 to 450 and accepts 300-token prompt"
    );
    assert!(
        room.admitted.takes_owed(),
        "concurrent pick observing room increase from 200 to 450 must still owe a sized-waiter wake"
    );
}

#[test]
fn request_room_rejects_uncapped_request_while_invalidated_during_restate_window() {
    use std::sync::{atomic::Ordering::SeqCst, Barrier};

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let sent = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: None,
        report_delay_ms: Some(0),
        ..SentSettings::default()
    }));
    let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&sent));
    rule.request_terms = super::RequestTerms {
        prompt: 0.0,
        output: 1.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("cap", (1, 0), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let worker = ready_worker("http://w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);

    let since = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let entered_bg = Arc::clone(&entered);
    let release_bg = Arc::clone(&release);
    let admitted_bg = Arc::clone(&admitted);
    let worker_bg = Arc::clone(&worker);
    let handle = thread::spawn(move || {
        let snap = LoadSnapshot::from_loads_for_test(vec![(
            worker_bg.url().to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        )]);
        look::at_the_look(move || {
            entered_bg.wait();
            release_bg.wait();
        });
        admitted_bg.reported(&snap, &clock, t0 + Duration::from_millis(1));
    });

    entered.wait();
    assert_eq!(since.load.restating.load(SeqCst) & 1, 1);
    since.sent(
        Part {
            tokens: 700,
            uncached: 0,
            output: 0,
        },
        0,
    );
    let uncapped_during = admitted
        .verdicts(&lim, None)
        .for_request(100, 0)
        .overloaded(Role::Single, (id, 0));
    release.wait();
    handle.join().expect("restate thread");

    assert_eq!(
        uncapped_during,
        Some(true),
        "invalidated room during restate must reject uncapped requests (asked == 0) too"
    );
    assert_eq!(
        admitted
            .verdicts(&lim, None)
            .for_request(100, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "after restate publishes fresh room 300, uncapped request fits again"
    );
}

#[test]
fn invalidated_request_rooms_preserve_refusal_without_binding_hit() {
    use std::sync::{atomic::Ordering::SeqCst, Barrier};

    use super::BandTerms;
    use crate::document::spec::QueueOrder;

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let sent = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: None,
        report_delay_ms: Some(0),
        ..SentSettings::default()
    }));
    let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&sent));
    rule.request_terms = super::RequestTerms {
        prompt: 0.0,
        output: 1.0,
    };
    let entries = BandEntries::of([BandTerms {
        bands: (i32::MIN, -1),
        queue_timeout_ms: 1000,
        queue_size: 4,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    }]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries,
    };
    let mut admitted = Admitted::new(1);
    admitted.arm_found_binding();
    admitted.admit("cap", (i32::MIN, -1), vec![rule], hold, [0]);
    admitted.mark_last_auto(false, true);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let worker = ready_worker("http://w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);

    let since = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let entered_bg = Arc::clone(&entered);
    let release_bg = Arc::clone(&release);
    let admitted_bg = Arc::clone(&admitted);
    let worker_bg = Arc::clone(&worker);
    let handle = thread::spawn(move || {
        let snap = LoadSnapshot::from_loads_for_test(vec![(
            worker_bg.url().to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        )]);
        look::at_the_look(move || {
            entered_bg.wait();
            release_bg.wait();
        });
        admitted_bg.reported(&snap, &clock, t0 + Duration::from_millis(1));
    });

    entered.wait();
    assert_eq!(since.load.restating.load(SeqCst) & 1, 1);
    since.sent(
        Part {
            tokens: 700,
            uncached: 0,
            output: 0,
        },
        0,
    );
    let verdict_during = admitted
        .verdicts(&lim, None)
        .for_request(100, 0)
        .overloaded(Role::Single, (id, 0));
    let binding_after_verdict = admitted.found_binding();
    release.wait();
    handle.join().expect("restate thread");

    assert_eq!(
        verdict_during,
        Some(true),
        "invalidated room during restate must still refuse uncapped request"
    );
    assert_eq!(
        binding_after_verdict,
        (0, false),
        "invalidated room during restate must not record binding evidence in RequestVerdicts"
    );

    // Steady even turn with invalidated room (post-restate pre-stabilize window) on booked::taken_on.
    let small = Part {
        tokens: 0,
        uncached: 0,
        output: 0,
    };
    assert!(lim.taken_on(0, (0, small), false));
    since.invalidate_rooms();
    assert!(
        !lim.taken_on(0, (0, small), false),
        "invalidated room must still refuse in booked::taken_on"
    );
    assert_eq!(
        admitted.found_binding(),
        (0, false),
        "invalidated room must not record binding evidence in booked::taken_on"
    );

    let prompt_over = Part {
        tokens: 400,
        uncached: 0,
        output: 0,
    };
    assert!(
        !lim.taken_on(0, (0, prompt_over), false),
        "invalidated room with exceeding send tokens must still refuse in booked::taken_on"
    );
    assert_eq!(
        admitted.found_binding(),
        (1, false),
        "invalidated request room must not mask independent send-cost rejection in booked::taken_on"
    );

    // Once finite room (300) is republished, a genuine 400-token output refusal records binding evidence.
    since.publish_request_room();
    let over_req = Part {
        tokens: 0,
        uncached: 0,
        output: 400,
    };
    assert!(!lim.taken_on(0, (0, over_req), false));
    assert_eq!(
        admitted.found_binding(),
        (2, false),
        "finite room exhaustion must still record binding evidence in booked::taken_on"
    );
}

#[test]
fn arrives_binding_checks_unbooking_before_free() {
    use smg_worker::test_support::without_runtime_state;

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries: BandEntries::default(),
    };
    let mut admitted = Admitted::new(1);
    admitted.arm_found_binding();
    admitted.admit("cap", (i32::MIN, -1), vec![rule], hold, [0]);
    admitted.mark_last_auto(false, true);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let worker = without_runtime_state(ready_worker("http://w0:8000", MODEL));
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);

    // 1. Active unbook hold: worker fills and unbook hold lifts between reads.
    assert!(lim.begin_unbook_hold());
    let (w_cb, a_cb, l_cb) = (Arc::clone(&worker), Arc::clone(&admitted), Arc::clone(&lim));
    at_the_room_step(move || {
        w_cb.increment_load();
        a_cb.recheck_unobservable_in_flight(&l_cb);
        l_cb.end_unbook_hold();
    });
    assert!(
        !lim.arrives_binding(0, false, true),
        "arrives_binding must check unbooking_closed before free during unbook hold"
    );

    // 2. Stale unobservable flag: worker fills and refresh clears stale between reads.
    worker.decrement_load();
    admitted.recheck_unobservable_in_flight(&lim);
    lim.mark_unobservable_stale();
    let (w_cb, a_cb, l_cb) = (Arc::clone(&worker), Arc::clone(&admitted), Arc::clone(&lim));
    at_the_room_step(move || {
        w_cb.increment_load();
        a_cb.recheck_unobservable_in_flight(&l_cb);
    });
    assert!(
        !lim.arrives_binding(0, false, true),
        "arrives_binding must check unbooking_closed before free during stale refresh"
    );
}

#[test]
fn arrives_binding_readiness_transition_does_not_record_stale_binding_hit() {
    use smg_worker::worker::WorkerStatus;

    use super::BandTerms;

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, None);
    let entries = BandEntries::of([BandTerms {
        bands: (i32::MIN, -1),
        queue_timeout_ms: 1000,
        queue_size: 4,
        limit_percent: 50,
        ..BandTerms::default()
    }]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries,
    };
    let mut admitted = Admitted::new(1);
    admitted.arm_found_binding();
    admitted.admit("cap", (i32::MIN, -1), vec![rule], hold, [0]);
    admitted.mark_last_auto(false, true);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let w0 = ready_worker("http://w0:8000", MODEL);
    let w1 = ready_worker("http://w1:8001", MODEL);
    let ids = [worker_id(&*w0), worker_id(&*w1)];
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    admitted.staffed(&lim, 0, (&list, &ids, None), None, &clock, t0);

    // w0 crosses lowered ceiling 1 at level 1 while w1 stays free (level 0 ceiling 2 untouched).
    let since0 = admitted.member_of(&lim, 0, (ids[0], 0)).expect("member 0");
    since0.sent(Part::default(), 0);
    assert_eq!(admitted.found_binding(), (0, false));

    let (w0_cb, w1_cb, a_cb) = (Arc::clone(&w0), Arc::clone(&w1), Arc::clone(&admitted));
    let mut fired = false;
    on_set_step(move || {
        if !fired {
            fired = true;
            w0_cb.set_status(WorkerStatus::NotReady);
            a_cb.swept(&DecisionClock::new(), t0);
            w1_cb.set_status(WorkerStatus::NotReady);
            a_cb.swept(&DecisionClock::new(), t0);
        }
    });
    let arrived = lim.arrives_binding(1, false, true);
    clear_set_step();

    assert!(!arrived, "pool with both workers NotReady must close");
    assert_eq!(
        admitted.found_binding(),
        (0, false),
        "readiness-only hold after overloaded peer turns NotReady must not record a binding hit"
    );

    // Converse: w0 returns Ready and crosses lowered ceiling 1 while w1 stays NotReady -> genuine hit.
    w0.set_status(WorkerStatus::Ready);
    admitted.swept(&clock, t0 + Duration::from_secs(1));
    since0.sent(Part::default(), 0);
    assert!(!lim.arrives_binding(1, false, true));
    assert_eq!(
        admitted.found_binding(),
        (1, false),
        "genuine lower-band hold with ready overloaded worker must record a binding hit"
    );
}

#[test]
fn found_binding_acquires_over_before_hits() {
    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries: BandEntries::default(),
    };
    let mut admitted = Admitted::new(1);
    admitted.arm_found_binding();
    admitted.admit("cap", (i32::MIN, -1), vec![rule], hold, [0]);
    admitted.mark_last_auto(false, true);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let w0 = ready_worker("http://w0:8000", MODEL);
    let id = worker_id(&*w0);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);
    let since0 = admitted.member_of(&lim, 0, (id, 0)).expect("member");

    assert_eq!(admitted.found_binding(), (0, false));
    let s_cb = Arc::clone(&since0);
    at_the_room_step(move || {
        s_cb.picked(Part::default(), 0);
    });
    let (hits1, over1) = admitted.found_binding();
    assert!(
        hits1 >= 1,
        "ceiling crossing observed during found_binding must include its hits increment; got ({hits1}, {over1})"
    );
    since0.unpicked(Part::default(), 0, false);
    assert_eq!(
        admitted.found_binding(),
        (hits1, false),
        "after clearing, the same single crossing must not appear as a fresh hit in the next window"
    );
}

#[test]
fn arrives_binding_shares_authoritative_free_counter_with_bookings_and_latch() {
    use std::sync::atomic::Ordering::SeqCst;

    use super::Binding;

    for free in [-2, -1, 0, 1, 2, i32::MIN, i32::MAX] {
        for binding in [-2, -1, 0, 1, 2] {
            let word = Binding::delta(free, binding);
            assert_eq!(Binding::unpack(word), (free, binding));
            assert_eq!(word as i32, free);
        }
    }

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries: BandEntries::default(),
    };
    let mut admitted = Admitted::new(1);
    admitted.arm_found_binding();
    admitted.admit("cap", (i32::MIN, -1), vec![rule], hold, [0]);
    admitted.mark_last_auto(false, true);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let w0 = ready_worker("http://w0:8000", MODEL);
    let w1 = ready_worker("http://w1:8001", MODEL);
    let ids = [worker_id(&*w0), worker_id(&*w1)];
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    admitted.staffed(&lim, 0, (&list, &ids, None), None, &clock, t0);
    let since1 = admitted.member_of(&lim, 0, (ids[1], 0)).expect("member 1");

    // w0 is free, w1 is overloaded, and one turn is out reserving the sole free worker.
    since1.picked(Part::default(), 0);
    assert!(lim.book(Part::default(), FIRST));
    assert!(!lim.candidate(Part::default()));
    assert_eq!(Binding::unpack(lim.pools[0].free[0].load(SeqCst)), (1, 1));

    // w0 closes and w1 reopens via PendingFree::apply on the single authoritative PoolRoom::free.
    lim.pools[0].free[0].fetch_add(Binding::delta(-1, 1), SeqCst);
    since1.unpicked(Part::default(), 0, false);
    assert_eq!(Binding::unpack(lim.pools[0].free[0].load(SeqCst)), (1, 1));
    assert!(!lim.candidate(Part::default()));
    assert!(!lim.open());
    assert!(lim.turn_stands(Part::default(), FIRST, 0, false));
    assert!(!lim.book(Part::default(), FIRST));
    assert!(
        !lim.arrives_binding(0, false, true),
        "arrives_binding must share the authoritative free counter and must not admit past a reserved turn"
    );
    lim.unbook(FIRST);
    assert!(lim.candidate(Part::default()));
    assert!(lim.arrives_binding(0, false, true));
}

#[test]
fn request_verdict_derives_binding_from_same_room_sample() {
    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let sent = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: None,
        report_delay_ms: Some(0),
        ..SentSettings::default()
    }));
    let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&sent));
    rule.request_terms = super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let hold = Hold {
        enforce: false,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries: BandEntries::default(),
    };
    let mut admitted = Admitted::new(1);
    admitted.arm_found_binding();
    admitted.admit("cap", (i32::MIN, -1), vec![rule], hold, [0]);
    admitted.mark_last_auto(false, true);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let worker = ready_worker("http://w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);
    let since = admitted.member_of(&lim, 0, (id, 0)).expect("member");

    let live_600 = Part {
        tokens: 600,
        uncached: 0,
        output: 0,
    };
    since.picked(live_600, 0);
    assert_eq!(admitted.found_binding(), (0, false));

    let s_cb = Arc::clone(&since);
    at_the_room_step(move || {
        s_cb.unpicked(live_600, 0, false);
    });
    let verdict = admitted
        .verdicts(&lim, None)
        .for_request(500, 0)
        .overloaded(Role::Single, (id, 0));
    assert_eq!(
        verdict,
        Some(true),
        "500-token prompt against 400 room must still be rejected"
    );
    assert_eq!(
        admitted.found_binding(),
        (1, false),
        "concurrent completion between loads must not erase binding evidence for a rejected request"
    );

    // Report-only rule vetoes first; overloaded_binding must keep scanning to a finite send rule.
    let mut rep = load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 100.0, None);
    rep.request_terms = super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut send = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&sent));
    send.index = 1;
    send.request_terms = super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted2 = Admitted::new(1);
    admitted2.arm_found_binding();
    admitted2.admit("cap", (i32::MIN, -1), vec![rep, send], hold, [0]);
    admitted2.mark_last_auto(false, true);
    let lim2 = admitted2.load_limits(0, MODEL).expect("load limits");
    let snap = LoadSnapshot::from_loads_for_test(vec![(
        worker.url().to_owned(),
        one_rank_load_reqs_only(5, 0.0, 0.0),
    )]);
    admitted2.staffed(&lim2, 0, (&list, &[id], None), Some(&snap), &clock, t0);
    let since2 = admitted2.member_of(&lim2, 0, (id, 0)).expect("member 2");
    since2.picked(live_600, 0);
    assert_eq!(
        admitted2
            .verdicts(&lim2, None)
            .for_request(100, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true)
    );
    assert_eq!(
        admitted2.found_binding(),
        (0, false),
        "report-only veto with send rule open (100 < 400) must not record a binding hit"
    );
    assert_eq!(
        admitted2
            .verdicts(&lim2, None)
            .for_request(500, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true)
    );
    assert_eq!(
        admitted2.found_binding(),
        (1, false),
        "overloaded_binding must continue past a report-only veto to record a finite send-rule refusal"
    );
}

#[test]
fn takes_preserves_live_in_flight_send_refusal_binding_hit() {
    use super::BandTerms;
    use crate::document::spec::QueueOrder;

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let mut rule = load_limit(&[(CostTerm::InFlight, 10.0)], 100.0, None);
    rule.request_terms = super::RequestTerms {
        prompt: 0.0,
        output: 1.0,
    };
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries: BandEntries::of([BandTerms {
            bands: (i32::MIN, -1),
            queue_timeout_ms: 1000,
            queue_size: 4,
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        }]),
    };
    let mut admitted = Admitted::new(1);
    admitted.arm_found_binding();
    admitted.admit("cap", (i32::MIN, -1), vec![rule], hold, [0]);
    admitted.mark_last_auto(false, true);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let worker = ready_worker("http://w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, t0);

    for _ in 0..4 {
        worker.increment_load();
    }
    admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(admitted.found_binding(), (0, false));

    // Increment from 4 to 5 ahead of observer room publication (room stays 60, live room is 50).
    let _defer = super::defer_in_flight_observers();
    worker.increment_load();
    let part = Part {
        tokens: 0,
        uncached: 0,
        output: 55,
    };
    assert!(
        !lim.taken_on(0, (0, part), false),
        "live in_flight=5 must reject 55 output tokens against ceiling 100"
    );
    assert_eq!(
        admitted.found_binding(),
        (1, false),
        "live send-rule refusal in takes_rules must record a binding hit even when cached room is still 60"
    );
}

#[test]
fn invalidated_room_preserves_post_veto_in_flight_send_binding_without_worker_reads() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use smg_worker::test_support::count_worker_reads;

    use super::BandTerms;
    use crate::document::spec::QueueOrder;

    let t0 = Instant::now();
    let clock = DecisionClock::new();
    let mut report_rule = load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 100.0, None);
    report_rule.request_terms = super::RequestTerms {
        prompt: 0.0,
        output: 1.0,
    };
    let mut send_rule = load_limit(
        &[(CostTerm::InFlight, 10.0), (CostTerm::SentTokens, 1.0)],
        1000.0,
        None,
    );
    send_rule.index = 1;
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries: BandEntries::of([BandTerms {
            bands: (i32::MIN, -1),
            queue_timeout_ms: 1000,
            queue_size: 4,
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        }]),
    };
    let mut admitted = Admitted::new(1);
    admitted.arm_found_binding();
    admitted.admit(
        "cap",
        (i32::MIN, -1),
        vec![report_rule, send_rule],
        hold,
        [0],
    );
    admitted.mark_last_auto(false, true);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("load limits");
    let reads = Arc::new(AtomicUsize::new(0));
    let worker = count_worker_reads(ready_worker("http://w0:8000", MODEL), Arc::clone(&reads));
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let snap = LoadSnapshot::from_loads_for_test(vec![(
        worker.url().to_owned(),
        one_rank_load_reqs_only(5, 0.0, 0.0),
    )]);
    for _ in 0..70 {
        worker.increment_load();
    }
    admitted.staffed(&lim, 0, (&list, &[id], None), Some(&snap), &clock, t0);
    let since = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    assert_eq!(admitted.found_binding(), (0, false));

    // Even-turn invalidation window: request rooms are -inf, but 70 * 10 + 410 > 1000 still binds.
    since.invalidate_rooms();
    reads.store(0, SeqCst);
    let part = Part {
        tokens: 400,
        uncached: 0,
        output: 60,
    };
    assert!(!lim.taken_on(0, (0, part), false));
    assert_eq!(
        reads.load(SeqCst),
        0,
        "post-veto binding check during room invalidation must not call Worker::load()"
    );
    assert_eq!(
        admitted.found_binding(),
        (1, false),
        "invalidated request rooms must preserve cached candidate.in_flight load in post-veto send checks"
    );

    // Converse: drop in_flight to 10 (100 + 410 <= 1000) -> no binding hit under invalidated room.
    for _ in 0..60 {
        worker.decrement_load();
    }
    admitted.reported(&snap, &clock, t0 + Duration::from_secs(1));
    since.invalidate_rooms();
    reads.store(0, SeqCst);
    assert!(!lim.taken_on(0, (0, part), false));
    assert_eq!(reads.load(SeqCst), 0);
    assert_eq!(
        admitted.found_binding(),
        (1, false),
        "nonbinding candidate.in_flight + sent.tokens under invalidated room must not add a hit"
    );
}

fn enforcing_spec(limit: u32) -> crate::document::AppliedSpec {
    use serde_json::json;

    use crate::{
        document::{
            spec::{Admission, PolicySpec},
            AppliedSpec,
        },
        stages::registry::StageRegistry,
    };

    let mut document = PolicySpec::preset("round_robin").expect("preset");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
}

#[test]
fn load_limits_and_room_serve_existing_rooms_without_locking_kept() {
    use std::sync::mpsc;

    use crate::engine::view::Phase;

    let spec = Arc::new(enforcing_spec(4));
    let admitted = spec.engine().admitted().expect("admission on");
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Empty
    ));
    let mut created: Vec<(String, Arc<LoadLimits>)> = Vec::new();
    for target_len in [1usize, 4, 12] {
        while created.len() < target_len {
            let model = format!("room-model-{}", created.len());
            let lim = admitted.load_limits(0, &model).expect("room created");
            created.push((model, lim));
        }
        let rooms = admitted.admissions[0].rooms.load();
        match target_len {
            1 => assert!(matches!(&**rooms, super::KnownRooms::Single(..))),
            4 => assert!(matches!(&**rooms, super::KnownRooms::Small(..))),
            _ => assert!(matches!(&**rooms, super::KnownRooms::Map(_))),
        }
        drop(rooms);
        let models: Vec<String> = created.iter().map(|(m, _)| m.clone()).collect();
        let (tx, rx) = mpsc::channel();
        let spec_t = Arc::clone(&spec);
        let kept = admitted.kept.lock();
        let handle = thread::spawn(move || {
            let adm = spec_t.engine().admitted().expect("admission on");
            let found: Vec<_> = models
                .iter()
                .map(|m| {
                    let direct = adm.load_limits(0, m).expect("existing load_limits");
                    let via_room = adm
                        .room(spec_t.engine(), "batch", m, Phase::Single)
                        .expect("existing room");
                    (direct, via_room)
                })
                .collect();
            let _ = tx.send(found);
        });
        let outcome = rx.recv_timeout(Duration::from_secs(60));
        drop(kept);
        handle.join().expect("lookup thread joins");
        let found = outcome.expect("existing room lookup must not block on Admitted::kept");
        assert_eq!(found.len(), created.len());
        for ((_, expected), (direct, via_room)) in created.iter().zip(&found) {
            assert!(Arc::ptr_eq(expected, direct));
            assert!(Arc::ptr_eq(expected, via_room));
        }
    }
}

#[test]
fn ticket_give_up_under_tickets_file_does_not_block_on_admitted_kept() {
    use std::sync::mpsc;

    use crate::{
        engine::{
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            PlaceRequest, Unplaced,
        },
        tracking::lease::ReleaseReason,
    };

    let spec = enforcing_spec(1);
    let admitted = Arc::clone(spec.engine().admitted().expect("admission on"));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker("http://giveup-w0:8000", MODEL)]);
    let list = PublishedList::new(workers);
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let first = engine.place(&req).expect("first request fills limit");
    let ticket = match engine.place(&req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected held ticket, got {other:?}"),
    };

    let room = Arc::clone(
        admitted.admissions[0]
            .rooms
            .load()
            .get(MODEL)
            .expect("existing room"),
    );
    assert!(room.has_waiters());

    let (tx, rx) = mpsc::channel();
    let kept = admitted.kept.lock();
    let handle = thread::spawn(move || {
        engine.give_up(ticket, ReleaseReason::Abandoned);
        let _ = tx.send(());
    });
    let outcome = rx.recv_timeout(Duration::from_secs(60));
    drop(kept);
    handle.join().expect("give_up thread joins");
    outcome.expect("ticket give_up under Tickets::file must not block on Admitted::kept");
    assert!(!room.has_waiters());
    drop(first);
    let mut client_ends = 0;
    admitted.tickets(|row| {
        if let Some((_, ends)) = row.ended.iter().flatten().find(|(b, _)| *b == Some(-100)) {
            client_ends += ends[TicketEnd::Client as usize];
        }
    });
    assert_eq!(client_ends, 1);
}

#[test]
fn concurrent_first_creation_returns_same_room_across_lookup_tiers() {
    use std::sync::{atomic::AtomicBool, Barrier};

    let mut admitted = Admitted::new(1);
    admitted.admit(
        "race",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let admitted = Arc::new(admitted);
    let mut expected: Vec<(String, Arc<LoadLimits>)> = Vec::new();
    const THREADS: usize = 8;
    for idx in 0..12usize {
        let model = format!("race-model-{idx}");
        let barrier = Arc::new(Barrier::new(THREADS + 1));
        let stop_reader = Arc::new(AtomicBool::new(false));
        let prior: Vec<(String, Arc<LoadLimits>)> = expected.clone();
        let reader_adm = Arc::clone(&admitted);
        let reader_stop = Arc::clone(&stop_reader);
        let reader_bar = Arc::clone(&barrier);
        let reader = thread::spawn(move || {
            reader_bar.wait();
            while !reader_stop.load(Relaxed) {
                for (name, lim) in &prior {
                    let got = reader_adm.load_limits(0, name).expect("published room");
                    assert!(Arc::ptr_eq(lim, &got));
                }
                thread::yield_now();
            }
        });
        let creators: Vec<_> = (0..THREADS)
            .map(|_| {
                let adm = Arc::clone(&admitted);
                let bar = Arc::clone(&barrier);
                let name = model.clone();
                thread::spawn(move || {
                    bar.wait();
                    adm.load_limits(0, &name).expect("created room")
                })
            })
            .collect();
        let results: Vec<_> = creators
            .into_iter()
            .map(|h| h.join().expect("creator joins"))
            .collect();
        stop_reader.store(true, Relaxed);
        reader.join().expect("reader joins");
        let first = &results[0];
        for other in &results[1..] {
            assert!(Arc::ptr_eq(first, other));
        }
        expected.push((model, Arc::clone(first)));
    }
    let snap_before = admitted.admissions[0].rooms.load_full();
    assert!(matches!(&*snap_before, super::KnownRooms::Map(_)));
    for (name, lim) in &expected {
        let again = admitted.load_limits(0, name).expect("cached room");
        assert!(Arc::ptr_eq(lim, &again));
    }
    assert!(Arc::ptr_eq(
        &snap_before,
        &admitted.admissions[0].rooms.load_full()
    ));
    let kept = admitted.kept.lock();
    assert_eq!(kept.known.len(), 12);
    assert_eq!(kept.known_by_number.len(), 12);
    for (name, lim) in &expected {
        let idx = kept.known_by_number[&lim.number()];
        assert!(Arc::ptr_eq(&kept.known[idx].load_limits, lim));
        assert_eq!(&*kept.known[idx].model, name.as_str());
    }
}

#[test]
fn retiring_quiescent_rooms_demotes_tiers_and_preserves_active_bookings_and_readers() {
    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally));
    admitted.admit("churn", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let clock = DecisionClock::new();
    let now = Instant::now();

    let mut active = Vec::new();
    for i in 0..12_usize {
        let model = format!("tier-model-{i}");
        let worker = ready_worker(&format!("http://tier-w-{i}:8000"), &model);
        let id = worker_id(&*worker);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker]);
        let lim = admitted.load_limits(0, &model).expect("room created");
        admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, now);
        active.push((model, list, id));
    }
    assert_eq!(admitted.retained_rooms(), (12, 12, 12));
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Map(_)
    ));

    // Record an active booking on model 0, then drop its worker list: booking must pin the room.
    let booked_id = active[0].2;
    let booked_lim = admitted.published_room(0, "tier-model-0").expect("room 0");
    let booked_number = booked_lim.number();
    assert!(admitted.record(
        Key::Seed(77),
        &booked_lim,
        Part::default(),
        FIRST,
        &Target {
            id: booked_id,
            ..Target::default()
        },
    ));
    drop(booked_lim);
    active.remove(0);

    admitted.swept(&clock, now + Duration::from_secs(1));
    assert_eq!(
        admitted.retained_rooms(),
        (12, 12, 12),
        "active booking must keep room pinned even after worker list drops"
    );
    assert_eq!(
        admitted
            .published_room(0, "tier-model-0")
            .map(|r| r.number()),
        Some(booked_number)
    );

    admitted.unbook(Key::Seed(77), FIRST);
    // Drop 7 more models alongside unbooked model 0 so 4 remain (demoting Map -> Small).
    active.drain(..7);
    admitted.swept(&clock, now + Duration::from_secs(2));
    assert_eq!(admitted.retained_rooms(), (4, 4, 4));
    assert!(
        admitted.published_room(0, "tier-model-0").is_none(),
        "unbooked room with no lists must retire"
    );
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Small(_)
    ));
    {
        let kept = admitted.kept.lock();
        for (model, _, _) in &active {
            let published = admitted.admissions[0].rooms.load();
            let lim = published.get(model).expect("surviving room published");
            let idx = kept.known_by_number[&lim.number()];
            assert!(Arc::ptr_eq(&kept.known[idx].load_limits, lim));
            assert_eq!(&*kept.known[idx].model, model.as_str());
        }
    }

    // Hold a lock-free snapshot guard across sweep to simulate a racing reader before Arc::clone.
    let guard = admitted.admissions[0].rooms.load();
    let raced_name = active[0].0.clone();
    let raced_worker = ready_worker("http://raced-rejoin:8000", &raced_name);
    let raced_id = worker_id(&*raced_worker);
    active.drain(..3);
    admitted.swept(&clock, now + Duration::from_secs(3));
    assert_eq!(
        admitted.retained_rooms(),
        (4, 4, 4),
        "concurrent KnownRooms guard must prevent retiring candidate rooms"
    );
    let raced = Arc::clone(guard.get(&raced_name).expect("room stays in old snapshot"));
    drop(guard);
    assert!(Arc::ptr_eq(
        &raced,
        &admitted.load_limits(0, &raced_name).expect("re-published")
    ));
    let rejoin_list: Arc<[Arc<dyn Worker>]> = Arc::from([raced_worker]);
    admitted.staffed(
        &raced,
        0,
        (&rejoin_list, &[raced_id], None),
        None,
        &clock,
        now + Duration::from_secs(3),
    );
    assert!(
        admitted.member_of(&raced, 0, (raced_id, 0)).is_some(),
        "raced room must remain registered in kept.known_by_number"
    );
    drop((rejoin_list, raced));

    // Once the guard and raced handle drop, all 3 drained rooms retire, demoting Small -> Single.
    admitted.swept(&clock, now + Duration::from_secs(4));
    assert_eq!(admitted.retained_rooms(), (1, 1, 1));
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Single(..)
    ));

    // Dropping the last active list retires the final room, demoting Single -> Empty.
    active.clear();
    admitted.swept(&clock, now + Duration::from_secs(5));
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Empty
    ));
}

#[test]
fn first_pass_reservation_prevents_room_retirement_until_finished() {
    for finish_taken in [false, true] {
        let mut admitted = Admitted::new(1);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let decode_rule = LoadLimitRule {
            role: "decode",
            pool: 1,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally))
        };
        let hold = Hold {
            enforce: true,
            share: Hold::FOLLOWS,
            queue_timeout_ms: 1000,
            queue_size: 4,
            retry_after_s: (1, 2),
            entries: BandEntries::NONE,
        };
        let first = super::FirstPass::default();
        admitted.admit("auto", (i32::MIN, -1), vec![decode_rule], hold, [0]);
        admitted.share_first(&first);

        let clock = DecisionClock::new();
        let now = Instant::now();
        let worker = ready_worker("http://firstpass-w0:8000", MODEL);
        let id = worker_id(&*worker);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker]);
        let lim = admitted.load_limits(0, MODEL).expect("room created");
        let number = lim.number();
        admitted.staffed(&lim, 1, (&list, &[id], None), None, &clock, now);
        // Pool FIRST against a DECODES-only limit reserves FirstPass without incrementing turns_out.
        assert!(lim.book(Part::default(), FIRST));
        drop((list, lim));

        admitted.swept(&clock, now + Duration::from_secs(1));
        assert_eq!(
            admitted.retained_rooms(),
            (1, 1, 1),
            "FirstPass reservation must prevent retirement (finish_taken={finish_taken})"
        );
        assert_eq!(
            admitted.published_room(0, MODEL).map(|r| r.number()),
            Some(number)
        );

        // First host count clears BEFORE_COUNT before the turn releases or completes.
        admitted.turn(|| 2, &clock, now + Duration::from_secs(2));
        let lim = admitted.published_room(0, MODEL).expect("room still kept");
        assert!(!lim.before_count());
        drop(lim);
        admitted.swept(&clock, now + Duration::from_secs(2));
        assert_eq!(
            admitted.retained_rooms(),
            (1, 1, 1),
            "unfinished FirstPass reservation still pins room after Admitted::turn"
        );

        let lim = admitted.published_room(0, MODEL).expect("room still kept");
        if finish_taken {
            lim.took_first_turn();
        } else {
            lim.unbook(FIRST);
        }
        drop(lim);
        admitted.swept(&clock, now + Duration::from_secs(3));
        assert_eq!(
            admitted.retained_rooms(),
            (0, 0, 0),
            "room must retire after normal release following Admitted::turn (finish_taken={finish_taken})"
        );
    }
}

#[test]
fn put_out_live_and_owed_entries_prevent_retirement_until_swept() {
    use crate::{
        document::spec::QueuePreemptible,
        engine::framework::admission::{put_out::Carried, BandTerms},
    };

    let entries = BandEntries::of([
        BandTerms {
            bands: (100, i32::MAX),
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -1),
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries,
    };
    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally));
    admitted.admit("preempt", (-100, 100), vec![rule], hold, [0]);

    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker = ready_worker("http://putout-w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker]);
    let lim = admitted.load_limits(0, MODEL).expect("room created");
    let number = lim.number();
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, now);
    let listed = admitted
        .list_placed(
            &lim,
            (Part::default(), FIRST, -100),
            &Target {
                id,
                ..Target::default()
            },
            Carried::default(),
        )
        .expect("preemptible entry listed");
    drop((list, lim));

    admitted.swept(&clock, now + Duration::from_secs(1));
    assert_eq!(
        admitted.retained_rooms(),
        (1, 1, 1),
        "live put_out listing must prevent retirement"
    );

    let lim = admitted.published_room(0, MODEL).expect("room kept");
    assert_eq!(lim.number(), number);
    let put_out = lim.put_out_list().expect("put_out list");
    assert!(!put_out.ended(&listed));
    put_out.owe();
    lim.waits(true);
    drop(lim);

    admitted.swept(&clock, now + Duration::from_secs(2));
    assert_eq!(
        admitted.retained_rooms(),
        (1, 1, 1),
        "waiting ticket with owed put_out room must prevent retirement"
    );

    let lim = admitted.published_room(0, MODEL).expect("room kept");
    lim.waits(false);
    drop(lim);
    admitted.swept(&clock, now + Duration::from_secs(3));
    assert_eq!(
        admitted.retained_rooms(),
        (0, 0, 0),
        "sweep forgiving dead owed entry with no waiters must retire room"
    );
}

#[test]
fn retiring_stale_and_healthy_rooms_writes_paired_edge_logs_across_drop_and_reappearance() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(QUEUED, 1.0)], 4.0, None);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let clock = DecisionClock::new();
    let now = Instant::now();

    let url = "http://edge-retire-w0:8000";
    let worker = ready_worker(url, MODEL);
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker]);
    let lim = admitted.load_limits(0, MODEL).expect("room created");
    let room1 = format!("room={}", lim.number());

    let warn_text = super::edges::tests::logged(|| {
        admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, now);
    });
    assert_eq!(warn_text.lines().count(), 1, "{warn_text}");
    for word in [
        "WARN",
        "counts no worker",
        "admission=batch",
        "model=model-a",
        room1.as_str(),
        "role=single",
        "load_limit=0",
    ] {
        assert!(warn_text.contains(word), "{word}: {warn_text}");
    }

    drop((list, lim));
    let retire_text = super::edges::tests::logged(|| {
        admitted.swept(&clock, now + Duration::from_secs(1));
    });
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    assert_eq!(retire_text.lines().count(), 1, "{retire_text}");
    for word in [
        "INFO",
        "an admission's load limit is retired: no list names the model",
        "admission=batch",
        "model=model-a",
        room1.as_str(),
        "role=single",
        "load_limit=0",
    ] {
        assert!(retire_text.contains(word), "{word}: {retire_text}");
    }

    // Reappearing with a counted worker stays quiet because retirement closed the prior warning.
    let worker2 = ready_worker(url, MODEL);
    let id2 = worker_id(&*worker2);
    let list2: Arc<[Arc<dyn Worker>]> = Arc::from([worker2]);
    let lim2 = admitted.load_limits(0, MODEL).expect("fresh room created");
    let room2 = format!("room={}", lim2.number());
    assert_ne!(room1, room2);
    let mut report = one_rank_load_reqs_only(1, 0.0, 0.0);
    let at = now + Duration::from_secs(2);
    report.sampled_at = Some(at);
    let loads = LoadSnapshot::from_loads_for_test(vec![(url.to_owned(), report)]);
    let healthy_text = super::edges::tests::logged(|| {
        admitted.staffed(&lim2, 0, (&list2, &[id2], None), Some(&loads), &clock, at);
    });
    assert!(healthy_text.is_empty(), "{healthy_text}");

    drop((list2, lim2));
    let healthy_retire = super::edges::tests::logged(|| {
        admitted.swept(&clock, now + Duration::from_secs(3));
    });
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    assert!(healthy_retire.is_empty(), "{healthy_retire}");

    // Reappearing healthy again stays quiet; reappearing uncounted warns cleanly.
    let worker3 = ready_worker(url, MODEL);
    let id3 = worker_id(&*worker3);
    let list3: Arc<[Arc<dyn Worker>]> = Arc::from([worker3]);
    let lim3 = admitted.load_limits(0, MODEL).expect("second fresh room");
    let at3 = now + Duration::from_secs(4);
    let mut report3 = one_rank_load_reqs_only(1, 0.0, 0.0);
    report3.sampled_at = Some(at3);
    let loads3 = LoadSnapshot::from_loads_for_test(vec![(url.to_owned(), report3)]);
    let healthy_again = super::edges::tests::logged(|| {
        admitted.staffed(&lim3, 0, (&list3, &[id3], None), Some(&loads3), &clock, at3);
    });
    assert!(healthy_again.is_empty(), "{healthy_again}");
    drop((list3, lim3));
    admitted.swept(&clock, now + Duration::from_secs(5));
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));

    let worker4 = ready_worker(url, MODEL);
    let id4 = worker_id(&*worker4);
    let list4: Arc<[Arc<dyn Worker>]> = Arc::from([worker4]);
    let lim4 = admitted.load_limits(0, MODEL).expect("third fresh room");
    let warn_again = super::edges::tests::logged(|| {
        admitted.staffed(
            &lim4,
            0,
            (&list4, &[id4], None),
            None,
            &clock,
            now + Duration::from_secs(6),
        );
    });
    assert_eq!(warn_again.lines().count(), 1, "{warn_again}");
    assert!(warn_again.contains("WARN") && warn_again.contains("counts no worker"));
}

#[test]
fn retiring_rooms_across_multiple_admissions_preserves_each_admissions_published_set() {
    let mut admitted = Admitted::new(2);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    for (idx, name) in [(0, "adm-drain"), (1, "adm-stay")] {
        let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally));
        admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [idx]);
    }
    let clock = DecisionClock::new();
    let now = Instant::now();

    let mut active_a = Vec::new();
    let mut active_b = Vec::new();
    for i in 0..10_usize {
        let model = format!("shared-model-{i}");
        for (adm, prefix, active) in [(0, "multi-a", &mut active_a), (1, "multi-b", &mut active_b)]
        {
            let worker = ready_worker(&format!("http://{prefix}-{i}:8000"), &model);
            let id = worker_id(&*worker);
            let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker]);
            let lim = admitted.load_limits(adm, &model).expect("room created");
            let number = lim.number();
            admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, now);
            active.push((model.clone(), list, number));
        }
    }
    assert_eq!(admitted.retained_rooms(), (20, 20, 20));
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Map(_)
    ));
    assert!(matches!(
        &**admitted.admissions[1].rooms.load(),
        super::KnownRooms::Map(_)
    ));

    let verify_published = |adm: usize, active: &[(String, super::Workers, u64)]| {
        let kept = admitted.kept.lock();
        for (model, _, number) in active {
            let published = admitted
                .published_room(adm, model)
                .expect("surviving room must stay published");
            assert_eq!(published.number(), *number);
            let idx = kept.known_by_number[number];
            assert_eq!(kept.known[idx].admission, adm);
            assert_eq!(&*kept.known[idx].model, model.as_str());
            assert!(Arc::ptr_eq(&kept.known[idx].load_limits, &published));
        }
    };

    // Drain adm 0 past DEMOTE_ROOMS (Map -> Small) alongside one retirement on adm 1 (stays Map).
    let retired_a: Vec<_> = active_a.drain(..6).map(|(m, _, _)| m).collect();
    let retired_b: Vec<_> = active_b.drain(..1).map(|(m, _, _)| m).collect();
    admitted.swept(&clock, now + Duration::from_secs(1));
    assert_eq!(admitted.retained_rooms(), (13, 13, 13));
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Small(_)
    ));
    assert!(matches!(
        &**admitted.admissions[1].rooms.load(),
        super::KnownRooms::Map(_)
    ));
    assert_eq!(admitted.admissions[0].rooms.load().len(), 4);
    assert_eq!(admitted.admissions[1].rooms.load().len(), 9);
    for model in &retired_a {
        assert!(admitted.published_room(0, model).is_none());
    }
    for model in &retired_b {
        assert!(admitted.published_room(1, model).is_none());
    }
    verify_published(0, &active_a);
    verify_published(1, &active_b);

    let retired_a2: Vec<_> = active_a.drain(..3).map(|(m, _, _)| m).collect();
    admitted.swept(&clock, now + Duration::from_secs(2));
    assert_eq!(admitted.retained_rooms(), (10, 10, 10));
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Single(..)
    ));
    assert!(matches!(
        &**admitted.admissions[1].rooms.load(),
        super::KnownRooms::Map(_)
    ));
    for model in &retired_a2 {
        assert!(admitted.published_room(0, model).is_none());
    }
    verify_published(0, &active_a);
    verify_published(1, &active_b);

    let last_a = active_a.pop().expect("one survivor on adm 0").0;
    admitted.swept(&clock, now + Duration::from_secs(3));
    assert_eq!(admitted.retained_rooms(), (9, 9, 9));
    assert!(matches!(
        &**admitted.admissions[0].rooms.load(),
        super::KnownRooms::Empty
    ));
    assert!(matches!(
        &**admitted.admissions[1].rooms.load(),
        super::KnownRooms::Map(_)
    ));
    assert!(admitted.published_room(0, &last_a).is_none());
    verify_published(1, &active_b);

    let (sample_model, _, sample_number) = &active_b[0];
    let hit = admitted
        .load_limits(1, sample_model)
        .expect("existing adm 1 room");
    assert_eq!(hit.number(), *sample_number);
    drop(hit);
    assert_eq!(admitted.retained_rooms(), (9, 9, 9));

    active_b.clear();
    admitted.swept(&clock, now + Duration::from_secs(4));
    assert_eq!(admitted.retained_rooms(), (0, 0, 0));
    assert!(matches!(
        &**admitted.admissions[1].rooms.load(),
        super::KnownRooms::Empty
    ));
}

#[test]
fn retiring_a_room_on_join_defers_host_waker_drop_until_after_kept_unlocks() {
    use std::{
        sync::atomic::{AtomicBool, Ordering::SeqCst},
        task::{Context, Wake, Waker},
    };

    use crate::{
        document::spec::QueuePreemptible,
        engine::framework::admission::{put_out::Carried, BandTerms},
    };

    struct CheckUnlockedOnDrop {
        admitted: Arc<Admitted>,
        dropped: Arc<AtomicBool>,
        saw_locked: Arc<AtomicBool>,
        reentered: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop observes kept lock state on waker drop"
    )]
    impl Wake for CheckUnlockedOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for CheckUnlockedOnDrop {
        fn drop(&mut self) {
            self.dropped.store(true, SeqCst);
            let locked = self.admitted.kept.is_locked();
            self.saw_locked.store(locked, SeqCst);
            if !locked {
                let _guard = self.admitted.kept.lock();
                self.reentered.store(true, SeqCst);
            }
            panic!("waker drop");
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (100, i32::MAX),
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -1),
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries,
    };
    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally));
    admitted.admit("preempt", (-100, 100), vec![rule], hold, [0]);
    let admitted = Arc::new(admitted);

    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker_a = ready_worker("http://waker-retire-a:8000", "retire-waker-a");
    let id_a = worker_id(&*worker_a);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([worker_a]);
    let lim_a = admitted
        .load_limits(0, "retire-waker-a")
        .expect("room a created");
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), None, &clock, now);
    let listed = admitted
        .list_placed(
            &lim_a,
            (Part::default(), FIRST, -100),
            &Target {
                id: id_a,
                ..Target::default()
            },
            Carried::default(),
        )
        .expect("preemptible entry listed");

    let dropped = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicBool::new(false));
    let waker = Waker::from(Arc::new(CheckUnlockedOnDrop {
        admitted: Arc::clone(&admitted),
        dropped: Arc::clone(&dropped),
        saw_locked: Arc::clone(&saw_locked),
        reentered: Arc::clone(&reentered),
    }));
    assert!(listed
        .poll_put_out(&mut Context::from_waker(&waker))
        .is_pending());
    drop(waker);
    assert!(!lim_a.put_out_list().expect("put_out list").ended(&listed));
    drop((listed, list_a, lim_a));
    assert!(!dropped.load(SeqCst));

    let worker_b = ready_worker("http://waker-join-b:8000", "join-waker-b");
    let id_b = worker_id(&*worker_b);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([worker_b]);
    let lim_b = admitted
        .load_limits(0, "join-waker-b")
        .expect("room b created");
    let mut deferred = super::DeferredDrops::default();
    admitted.staffed_into(
        &lim_b,
        0,
        (&list_b, &[id_b], None),
        None,
        (&clock, now + Duration::from_secs(1)),
        &mut deferred,
    );
    assert_eq!(admitted.retained_rooms(), (1, 1, 1));
    assert!(admitted.published_room(0, "retire-waker-a").is_none());
    assert!(
        !dropped.load(SeqCst),
        "retired room host waker must wait for DeferredDrops outside kept"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "retired room host waker must never drop under kept"
    );

    deferred.panic = Some(Box::new("list"));
    let raised = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(deferred)));
    let panic = raised.expect_err("the first panic is raised");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"list"));
    assert!(
        dropped.load(SeqCst),
        "dropping DeferredDrops must drop the retired room and its waker"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "retired room host waker drop must observe kept unlocked"
    );
    assert!(
        reentered.load(SeqCst),
        "retired room host waker drop must re-enter kept without deadlocking"
    );
    drop((list_b, lim_b));
}

#[test]
fn active_room_sweep_drops_host_waker_outside_kept_and_shard_lock() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::{
            atomic::{AtomicBool, Ordering::SeqCst},
            mpsc, Weak,
        },
        task::{Context, Wake, Waker},
        thread,
    };

    use crate::{
        document::spec::QueuePreemptible,
        engine::framework::admission::{put_out::Carried, BandTerms},
    };

    struct ReenterOnDrop {
        admitted: Arc<Admitted>,
        room: Weak<LoadLimits>,
        dropped: Arc<AtomicBool>,
        reentered_kept: Arc<AtomicBool>,
        reentered_shard: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop re-enters kept and shard lock on waker drop"
    )]
    impl Wake for ReenterOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for ReenterOnDrop {
        fn drop(&mut self) {
            self.dropped.store(true, SeqCst);
            self.admitted.uses_told(|_, _| {});
            self.reentered_kept.store(true, SeqCst);
            if let Some(room) = self.room.upgrade() {
                let _held = room.put_out_list().expect("put_out list").held();
                self.reentered_shard.store(true, SeqCst);
            }
            panic!("waker drop");
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (100, i32::MAX),
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -1),
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries,
    };
    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally));
    admitted.admit("preempt", (-100, 100), vec![rule], hold, [0]);
    let admitted = Arc::new(admitted);

    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker_a = ready_worker("http://waker-sweep-a:8000", "sweep-waker-a");
    let id_a = worker_id(&*worker_a);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([worker_a]);
    let lim_a = admitted
        .load_limits(0, "sweep-waker-a")
        .expect("room a created");
    let weak_a = Arc::downgrade(&lim_a);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), None, &clock, now);
    let listed = admitted
        .list_placed(
            &lim_a,
            (Part::default(), FIRST, -100),
            &Target {
                id: id_a,
                ..Target::default()
            },
            Carried::default(),
        )
        .expect("preemptible entry listed");

    let dropped = Arc::new(AtomicBool::new(false));
    let reentered_kept = Arc::new(AtomicBool::new(false));
    let reentered_shard = Arc::new(AtomicBool::new(false));
    let waker = Waker::from(Arc::new(ReenterOnDrop {
        admitted: Arc::clone(&admitted),
        room: weak_a,
        dropped: Arc::clone(&dropped),
        reentered_kept: Arc::clone(&reentered_kept),
        reentered_shard: Arc::clone(&reentered_shard),
    }));
    assert!(listed
        .poll_put_out(&mut Context::from_waker(&waker))
        .is_pending());
    drop(waker);
    assert!(!lim_a.put_out_list().expect("put_out list").ended(&listed));
    drop(listed);
    assert!(!dropped.load(SeqCst));

    let (tx, rx) = mpsc::channel();
    let admitted_sweep = Arc::clone(&admitted);
    let sweep_at = now + Duration::from_secs(2);
    let handle = thread::spawn(move || {
        let (mut swept, _) = admitted_sweep.swept(&clock, sweep_at);
        let dropped_before = dropped.load(SeqCst);
        swept.panic = Some(Box::new("earlier"));
        let raised = catch_unwind(AssertUnwindSafe(|| drop(swept)));
        let _ = tx.send((dropped_before, raised.err()));
    });
    let (dropped_before, err) = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("sweep must not deadlock dropping host waker under kept or shard lock");
    handle.join().expect("sweep thread finished");
    assert!(
        !dropped_before,
        "swept listings must wait for DeferredDrops outside kept and shard lock"
    );
    assert_eq!(
        err.as_ref().and_then(|p| p.downcast_ref::<&str>()),
        Some(&"earlier")
    );
    assert!(reentered_kept.load(SeqCst));
    assert!(reentered_shard.load(SeqCst));
    assert_eq!(lim_a.put_out_list().expect("put_out list").held(), (0, 0));
    drop((list_a, lim_a));
}

#[test]
fn reusing_a_deferred_room_after_join_drops_ended_wakers_outside_locks_without_deadlock() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::{
            atomic::{AtomicUsize, Ordering::SeqCst},
            mpsc, Weak,
        },
        task::{Context, Wake, Waker},
        thread,
    };

    use crate::{
        document::spec::QueuePreemptible,
        engine::framework::admission::{put_out::Carried, BandTerms},
    };

    struct SweepOnDrop {
        admitted: Arc<Admitted>,
        clock: DecisionClock,
        at: Instant,
        dropped: Arc<AtomicUsize>,
        reentered_sweep: Arc<AtomicUsize>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop calls swept() to re-enter kept and every shard lock"
    )]
    impl Wake for SweepOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for SweepOnDrop {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, SeqCst);
            let _ = self.admitted.swept(&self.clock, self.at);
            self.reentered_sweep.fetch_add(1, SeqCst);
        }
    }

    struct ProbeLocksOnDrop {
        admitted: Arc<Admitted>,
        room: Weak<LoadLimits>,
        dropped: Arc<AtomicUsize>,
        reentered: Arc<AtomicUsize>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop re-enters kept and shard.listed without retiring the room"
    )]
    impl Wake for ProbeLocksOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for ProbeLocksOnDrop {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, SeqCst);
            self.admitted.uses_told(|_, _| {});
            if let Some(room) = self.room.upgrade() {
                let _held = room.put_out_list().expect("put_out list").held();
                self.reentered.fetch_add(1, SeqCst);
            }
            panic!("waker drop");
        }
    }

    let make_admitted = || {
        let entries = BandEntries::of([
            BandTerms {
                bands: (100, i32::MAX),
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-100, -1),
                ..BandTerms::default()
            },
        ])
        .putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]);
        let hold = Hold {
            enforce: true,
            share: 1.0,
            queue_timeout_ms: 1000,
            queue_size: 4,
            retry_after_s: (1, 2),
            entries,
        };
        let mut admitted = Admitted::new(1);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 32.0, Some(&tally));
        admitted.admit("preempt", (-100, 100), vec![rule], hold, [0]);
        Arc::new(admitted)
    };

    // Phase 1: Waker::drop calls `admitted.swept(...)` directly (DecisionEngine::sweep path).
    // Draining ended listings on B's deferred join drops them outside `kept` and `shard.listed`
    // ahead of room A reuse.
    {
        let admitted = make_admitted();
        let clock = DecisionClock::new();
        let now = Instant::now();
        let worker_a = ready_worker("http://sweep-reuse-a:8000", "sweep-reuse-a");
        let id_a = worker_id(&*worker_a);
        let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([worker_a]);
        let lim_a = admitted
            .load_limits(0, "sweep-reuse-a")
            .expect("room a created");
        admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), None, &clock, now);
        let target_a = Target {
            id: id_a,
            ..Target::default()
        };
        let dropped = Arc::new(AtomicUsize::new(0));
        let reentered_sweep = Arc::new(AtomicUsize::new(0));
        let ended = admitted
            .list_placed(
                &lim_a,
                (Part::default(), FIRST, -100),
                &target_a,
                Carried::default(),
            )
            .expect("ended entry listed");
        let w = Waker::from(Arc::new(SweepOnDrop {
            admitted: Arc::clone(&admitted),
            clock: DecisionClock::new(),
            at: now + Duration::from_secs(3),
            dropped: Arc::clone(&dropped),
            reentered_sweep: Arc::clone(&reentered_sweep),
        }));
        assert!(ended
            .poll_put_out(&mut Context::from_waker(&w))
            .is_pending());
        drop(w);
        assert!(!lim_a.put_out_list().expect("put_out list").ended(&ended));
        drop((ended, list_a, lim_a));

        let (tx, rx) = mpsc::channel();
        let admitted_bg = Arc::clone(&admitted);
        let dropped_bg = Arc::clone(&dropped);
        let handle = thread::spawn(move || {
            let worker_b = ready_worker("http://sweep-reuse-b:8000", "sweep-reuse-b");
            let id_b = worker_id(&*worker_b);
            let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([worker_b]);
            let lim_b = admitted_bg
                .load_limits(0, "sweep-reuse-b")
                .expect("room b created");
            let mut join_deferred = super::DeferredDrops::default();
            let joins = [Some((0, (&list_b, None, &[id_b][..], None, 0))), None, None];
            admitted_bg.staffed_into_pools(
                &lim_b,
                &joins,
                None,
                (&clock, now + Duration::from_secs(1), true),
                &mut join_deferred,
                (|_| true, |_| {}),
            );
            let dropped_before = dropped_bg.load(SeqCst);
            drop(join_deferred);
            let dropped_after_join = dropped_bg.load(SeqCst);

            let lim_a_again = admitted_bg
                .load_limits(0, "sweep-reuse-a")
                .expect("room a available for reuse");
            let worker_a2 = ready_worker("http://sweep-reuse-a2:8000", "sweep-reuse-a");
            let id_a2 = worker_id(&*worker_a2);
            let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([worker_a2]);
            admitted_bg.staffed(
                &lim_a_again,
                0,
                (&list_a2, &[id_a2], None),
                None,
                &clock,
                now + Duration::from_secs(2),
            );
            let target_a2 = Target {
                id: id_a2,
                ..Target::default()
            };
            let mut reused = Vec::with_capacity(16);
            for _ in 0..16 {
                reused.push(
                    admitted_bg
                        .list_placed(
                            &lim_a_again,
                            (Part::default(), FIRST, -100),
                            &target_a2,
                            Carried::default(),
                        )
                        .expect("reused room lists cleanly"),
                );
            }
            for entry in &reused {
                let _ = lim_a_again
                    .put_out_list()
                    .expect("put_out list")
                    .ended(entry);
            }
            drop((reused, list_a2, lim_a_again, list_b, lim_b));
            let _ = tx.send((dropped_before, dropped_after_join));
        });
        let (dropped_before, dropped_after_join) = rx
            .recv_timeout(Duration::from_secs(60))
            .expect("reusing a deferred room after join must not deadlock when waker calls sweep");
        handle.join().expect("thread finished");
        assert_eq!(dropped_before, 0);
        assert_eq!(dropped_after_join, 1);
        assert_eq!(reentered_sweep.load(SeqCst), 1);
    }

    // Phase 2: Room A stays published across B's join with both ended and committed listings
    // drained to (0, 0) outside `kept` and `shard.listed`, preserving panic precedence and
    // surviving 16 new same-band listings on the preserved room.
    let admitted = make_admitted();
    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker_a = ready_worker("http://reuse-waker-a:8000", "reuse-waker-a");
    let id_a = worker_id(&*worker_a);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([worker_a]);
    let lim_a = admitted
        .load_limits(0, "reuse-waker-a")
        .expect("room a created");
    let weak_a = Arc::downgrade(&lim_a);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), None, &clock, now);
    let target_a = Target {
        id: id_a,
        ..Target::default()
    };

    let dropped = Arc::new(AtomicUsize::new(0));
    let reentered = Arc::new(AtomicUsize::new(0));
    let make_waker = || {
        Waker::from(Arc::new(ProbeLocksOnDrop {
            admitted: Arc::clone(&admitted),
            room: Weak::clone(&weak_a),
            dropped: Arc::clone(&dropped),
            reentered: Arc::clone(&reentered),
        }))
    };

    let ended = admitted
        .list_placed(
            &lim_a,
            (Part::default(), FIRST, -100),
            &target_a,
            Carried::default(),
        )
        .expect("ended entry listed");
    let w1 = make_waker();
    assert!(ended
        .poll_put_out(&mut Context::from_waker(&w1))
        .is_pending());
    drop(w1);
    let committed = admitted
        .list_placed(
            &lim_a,
            (Part::default(), FIRST, -100),
            &target_a,
            Carried::default(),
        )
        .expect("committed entry listed");
    let w2 = make_waker();
    assert!(committed
        .poll_put_out(&mut Context::from_waker(&w2))
        .is_pending());
    drop(w2);
    let list_out = lim_a.put_out_list().expect("put_out list");
    assert!(!list_out.ended(&ended));
    assert!(list_out.commit(&committed));
    drop((ended, committed, list_a, lim_a));
    assert_eq!(dropped.load(SeqCst), 0);

    let (tx, rx) = mpsc::channel();
    let admitted_bg = Arc::clone(&admitted);
    let dropped_bg = Arc::clone(&dropped);
    let handle = thread::spawn(move || {
        let worker_b = ready_worker("http://reuse-waker-b:8000", "reuse-waker-b");
        let id_b = worker_id(&*worker_b);
        let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([worker_b]);
        let lim_b = admitted_bg
            .load_limits(0, "reuse-waker-b")
            .expect("room b created");
        let mut join_deferred = super::DeferredDrops::default();
        let joins = [Some((0, (&list_b, None, &[id_b][..], None, 0))), None, None];
        admitted_bg.staffed_into_pools(
            &lim_b,
            &joins,
            None,
            (&clock, now + Duration::from_secs(1), true),
            &mut join_deferred,
            (|_| true, |_| {}),
        );
        let dropped_before = dropped_bg.load(SeqCst);
        join_deferred.panic = Some(Box::new("earlier"));
        let raised = catch_unwind(AssertUnwindSafe(|| drop(join_deferred)));

        let lim_a_again = admitted_bg
            .published_room(0, "reuse-waker-a")
            .expect("deferred join keeps previously staffed room a");
        let held_after_join = lim_a_again.put_out_list().expect("put_out list").held();
        let dropped_after_join = dropped_bg.load(SeqCst);

        let worker_a2 = ready_worker("http://reuse-waker-a2:8000", "reuse-waker-a");
        let id_a2 = worker_id(&*worker_a2);
        let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([worker_a2]);
        admitted_bg.staffed(
            &lim_a_again,
            0,
            (&list_a2, &[id_a2], None),
            None,
            &clock,
            now + Duration::from_secs(2),
        );
        let target_a2 = Target {
            id: id_a2,
            ..Target::default()
        };
        let mut reused = Vec::with_capacity(16);
        for _ in 0..16 {
            reused.push(
                admitted_bg
                    .list_placed(
                        &lim_a_again,
                        (Part::default(), FIRST, -100),
                        &target_a2,
                        Carried::default(),
                    )
                    .expect("reused room lists cleanly"),
            );
        }
        for entry in &reused {
            let _ = lim_a_again
                .put_out_list()
                .expect("put_out list")
                .ended(entry);
        }
        drop((reused, list_a2, lim_a_again, list_b, lim_b));
        let _ = tx.send((
            dropped_before,
            dropped_after_join,
            held_after_join,
            raised.err(),
        ));
    });

    let (dropped_before, dropped_after_join, held_after_join, err) = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("reusing a deferred room after join must not deadlock on a pre-join host waker");
    handle.join().expect("thread finished");
    assert_eq!(dropped_before, 0);
    assert_eq!(dropped_after_join, 2);
    assert_eq!(held_after_join, (0, 0));
    assert_eq!(reentered.load(SeqCst), 2);
    assert_eq!(
        err.as_ref().and_then(|p| p.downcast_ref::<&str>()),
        Some(&"earlier")
    );
}

#[test]
fn reentrant_join_from_list_as_waker_drop_does_not_deadlock_on_shard_lock() {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering::SeqCst},
            mpsc,
        },
        task::{Context, Wake, Waker},
        thread,
    };

    use crate::{
        document::spec::QueuePreemptible,
        engine::framework::admission::{put_out::Carried, BandTerms},
    };

    struct JoinOtherOnDrop {
        admitted: Arc<Admitted>,
        clock: DecisionClock,
        at: Instant,
        joined: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop triggers a deferred join for model B while room A holds shard.listed"
    )]
    impl Wake for JoinOtherOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for JoinOtherOnDrop {
        fn drop(&mut self) {
            let worker_b = ready_worker("http://reenter-join-b:8000", "reenter-join-b");
            let id_b = worker_id(&*worker_b);
            let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([worker_b]);
            let lim_b = self
                .admitted
                .load_limits(0, "reenter-join-b")
                .expect("room b created");
            let mut deferred = super::DeferredDrops::default();
            let joins = [Some((0, (&list_b, None, &[id_b][..], None, 0))), None, None];
            self.admitted.staffed_into_pools(
                &lim_b,
                &joins,
                None,
                (&self.clock, self.at, true),
                &mut deferred,
                (|_| true, |_| {}),
            );
            drop((deferred, list_b, lim_b));
            self.joined.store(true, SeqCst);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (100, i32::MAX),
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -1),
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries,
    };
    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 32.0, Some(&tally));
    admitted.admit("preempt", (-100, 100), vec![rule], hold, [0]);
    let admitted = Arc::new(admitted);

    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker_a = ready_worker("http://reenter-join-a:8000", "reenter-join-a");
    let id_a = worker_id(&*worker_a);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([worker_a]);
    let lim_a = admitted
        .load_limits(0, "reenter-join-a")
        .expect("room a created");
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), None, &clock, now);
    let target_a = Target {
        id: id_a,
        ..Target::default()
    };

    let joined = Arc::new(AtomicBool::new(false));
    let ended = admitted
        .list_placed(
            &lim_a,
            (Part::default(), FIRST, -100),
            &target_a,
            Carried::default(),
        )
        .expect("ended entry listed");
    let w = Waker::from(Arc::new(JoinOtherOnDrop {
        admitted: Arc::clone(&admitted),
        clock: DecisionClock::new(),
        at: now + Duration::from_secs(1),
        joined: Arc::clone(&joined),
    }));
    assert!(ended
        .poll_put_out(&mut Context::from_waker(&w))
        .is_pending());
    drop(w);
    assert!(!lim_a.put_out_list().expect("put_out list").ended(&ended));
    // Drop A's worker list while keeping `lim_a` alive (as `offer.room` stays live across `list_as`).
    drop((ended, list_a));

    let (tx, rx) = mpsc::channel();
    let admitted_bg = Arc::clone(&admitted);
    let handle = thread::spawn(move || {
        // End each of the 15 intermediate listings immediately so the room is quiescent
        // (`live == 0` everywhere) before the 16th placement wraps back to shard 0 and prunes
        // `ended` (dropping its waker outside `shard.listed` before `live` increments at `list_as`).
        let list_out = lim_a.put_out_list().expect("put_out list");
        for _ in 0..15 {
            let entry = admitted_bg
                .list_placed(
                    &lim_a,
                    (Part::default(), FIRST, -100),
                    &target_a,
                    Carried::default(),
                )
                .expect("intermediate listing succeeds");
            assert!(!list_out.ended(&entry));
        }
        assert!(
            lim_a.is_quiescent(),
            "room must be quiescent before the 16th placement so only strong_count == 2 guards it"
        );
        let wrapping = admitted_bg
            .list_placed(
                &lim_a,
                (Part::default(), FIRST, -100),
                &target_a,
                Carried::default(),
            )
            .expect("16th listing succeeds");
        assert!(!list_out.ended(&wrapping));
        drop((wrapping, lim_a));
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(60)).expect(
        "re-entrant deferred join from list_as waker drop must not deadlock on shard.listed",
    );
    handle.join().expect("thread finished");
    assert!(joined.load(SeqCst));
}

#[test]
fn deferred_join_preserves_owed_preemption_credit() {
    use crate::{document::spec::QueuePreemptible, engine::framework::admission::BandTerms};

    let entries = BandEntries::of([
        BandTerms {
            bands: (100, i32::MAX),
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -1),
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries,
    };
    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally));
    admitted.admit("preempt", (-100, 100), vec![rule], hold, [0]);

    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker_a = ready_worker("http://owed-defer-a:8000", "owed-defer-a");
    let id_a = worker_id(&*worker_a);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([worker_a]);
    let lim_a = admitted
        .load_limits(0, "owed-defer-a")
        .expect("room a created");
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), None, &clock, now);
    lim_a.put_out_list().expect("put_out list").owe();
    drop((list_a, lim_a));

    let worker_b = ready_worker("http://owed-defer-b:8000", "owed-defer-b");
    let id_b = worker_id(&*worker_b);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([worker_b]);
    let lim_b = admitted
        .load_limits(0, "owed-defer-b")
        .expect("room b created");
    let mut deferred = super::DeferredDrops::default();
    let joins = [Some((0, (&list_b, None, &[id_b][..], None, 0))), None, None];
    admitted.staffed_into_pools(
        &lim_b,
        &joins,
        None,
        (&clock, now + Duration::from_secs(1), true),
        &mut deferred,
        (|_| true, |_| {}),
    );
    drop((deferred, list_b, lim_b));

    let lim_a = admitted
        .published_room(0, "owed-defer-a")
        .expect("room a stays published with owed credit");
    let list_out = lim_a.put_out_list().expect("put_out list");
    assert!(
        list_out.take_owed(),
        "deferred join must preserve an owed preemption credit"
    );
    assert!(!list_out.take_owed(), "only one credit was owed");

    // Also pin `forgive = false` directly against a racing `owe()` after `is_quiescent()`.
    list_out.owe();
    let mut drained = Vec::new();
    lim_a.sweep_put_out(&mut drained, false);
    assert!(
        list_out.take_owed(),
        "sweep_put_out(..., false) must not forgive owed preemption credits"
    );
    assert!(!list_out.take_owed());
}

#[test]
fn panicking_subscriber_during_retirement_logging_preserves_surviving_room_index() {
    use std::{
        io,
        panic::{catch_unwind, panic_any, AssertUnwindSafe},
        sync::atomic::{AtomicBool, Ordering::SeqCst},
    };

    struct PanicOnRetired {
        armed: Arc<AtomicBool>,
        buf: String,
    }

    impl io::Write for PanicOnRetired {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.armed.load(SeqCst) {
                self.buf.push_str(&String::from_utf8_lossy(bytes));
                if self.buf.contains("is retired") {
                    self.armed.store(false, SeqCst);
                    panic_any("tracing subscriber unwind on say_retired");
                }
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(QUEUED, 1.0)], 4.0, None);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let clock = DecisionClock::new();
    let now = Instant::now();

    // Slot 0: stale room that will swap_remove on sweep and trigger say_retired.
    let w0 = ready_worker("http://panic-retire-0:8000", "stale-slot-0");
    let id0 = worker_id(&*w0);
    let list0: Arc<[Arc<dyn Worker>]> = Arc::from([w0]);
    let lim0 = admitted.load_limits(0, "stale-slot-0").expect("room 0");
    let num0 = lim0.number();
    admitted.staffed(&lim0, 0, (&list0, &[id0], None), None, &clock, now);

    // Slot 1: live healthy room that swap_remove(0) moves into slot 0.
    let url1 = "http://panic-survive-1:8000";
    let w1 = ready_worker(url1, "live-slot-1");
    let id1 = worker_id(&*w1);
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([w1]);
    let lim1 = admitted.load_limits(0, "live-slot-1").expect("room 1");
    let num1 = lim1.number();
    let mut rep1 = one_rank_load_reqs_only(1, 0.0, 0.0);
    rep1.sampled_at = Some(now);
    let loads1 = LoadSnapshot::from_loads_for_test(vec![(url1.to_owned(), rep1)]);
    admitted.staffed(&lim1, 0, (&list1, &[id1], None), Some(&loads1), &clock, now);

    drop((list0, lim0));

    let armed = Arc::new(AtomicBool::new(true));
    let writer_armed = Arc::clone(&armed);
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || PanicOnRetired {
            armed: Arc::clone(&writer_armed),
            buf: String::new(),
        })
        .finish();

    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _kept = subscribe(subscriber);
        let (mut deferred, _) = admitted.swept(&clock, now + Duration::from_secs(1));
        deferred.panic = Some(Box::new("list"));
    }));
    let panic = unwound.expect_err("the first panic is raised");
    assert_eq!(
        panic.downcast_ref::<&str>(),
        Some(&"list"),
        "a tracing subscriber's panic during say_retired must not replace the first"
    );
    assert!(!armed.load(SeqCst));

    assert_eq!(admitted.retained_rooms(), (1, 1, 1));
    {
        let kept = admitted.kept.lock();
        assert!(!kept.known_by_number.contains_key(&num0));
        assert_eq!(kept.known_by_number.get(&num1), Some(&0));
        assert!(Arc::ptr_eq(&kept.known[0].load_limits, &lim1));
    }

    let url1b = "http://panic-survive-1b:8000";
    let w1b = ready_worker(url1b, "live-slot-1");
    let id1b = worker_id(&*w1b);
    let list1b: Arc<[Arc<dyn Worker>]> = Arc::from([w1b]);
    let at2 = now + Duration::from_secs(2);
    let mut rep1b = one_rank_load_reqs_only(1, 0.0, 0.0);
    rep1b.sampled_at = Some(at2);
    let loads1b = LoadSnapshot::from_loads_for_test(vec![(url1b.to_owned(), rep1b)]);
    admitted.staffed(
        &lim1,
        0,
        (&list1b, &[id1b], None),
        Some(&loads1b),
        &clock,
        at2,
    );
    assert!(
        admitted.member_of(&lim1, 0, (id1b, 0)).is_some(),
        "surviving room must remain indexable in staffed_into after subscriber unwind"
    );
    drop((list1, list1b, lim1));
}

#[test]
fn panicking_subscriber_during_retirement_logging_keeps_join_panic_unlocked_and_wakes_tickets() {
    use std::{
        io,
        panic::{catch_unwind, panic_any, AssertUnwindSafe},
        sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst},
    };

    use smg_worker::test_support::{panicking_reads_with, PANIC_METADATA};

    struct PanicOnRetired {
        armed: Arc<AtomicBool>,
        buf: String,
    }

    impl io::Write for PanicOnRetired {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.armed.load(SeqCst) {
                self.buf.push_str(&String::from_utf8_lossy(bytes));
                if self.buf.contains("is retired") {
                    self.armed.store(false, SeqCst);
                    panic_any("tracing subscriber unwind on say_retired");
                }
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct WakeGuard {
        deferred: super::DeferredDrops,
        woke: Arc<AtomicBool>,
    }

    impl Drop for WakeGuard {
        fn drop(&mut self) {
            let drops = std::mem::take(&mut self.deferred);
            let woke = Arc::clone(&self.woke);
            drops.finish(|| {
                woke.store(true, SeqCst);
            });
        }
    }

    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(QUEUED, 1.0)], 4.0, None);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let clock = Arc::new(DecisionClock::new());
    let now = Instant::now();

    let w0 = ready_worker("http://join-sub-stale-0:8000", "stale-join-0");
    let id0 = worker_id(&*w0);
    let list0: Arc<[Arc<dyn Worker>]> = Arc::from([w0]);
    let lim0 = admitted.load_limits(0, "stale-join-0").expect("room 0");
    admitted.staffed(&lim0, 0, (&list0, &[id0], None), None, &clock, now);

    let url1 = "http://join-sub-live-1:8000";
    let w1 = ready_worker(url1, "live-join-1");
    let id1 = worker_id(&*w1);
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([w1]);
    let lim1 = admitted.load_limits(0, "live-join-1").expect("room 1");
    let mut over = one_rank_load_reqs_only(10, 0.0, 0.0);
    over.sampled_at = Some(now);
    let loads_over = LoadSnapshot::from_loads_for_test(vec![(url1.to_owned(), over)]);
    admitted.staffed(
        &lim1,
        0,
        (&list1, &[id1], None),
        Some(&loads_over),
        &clock,
        now,
    );
    lim1.waits(true);
    drop((list0, lim0));

    let at1 = now + Duration::from_secs(1);
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_reentered = Arc::clone(&reentered);
    let on_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if hook_admitted.kept.is_locked() {
            hook_locked.store(true, SeqCst);
            return;
        }
        let _ = hook_admitted.swept(&hook_clock, at1);
        hook_reentered.fetch_add(1, SeqCst);
    });

    let url1b = "http://join-sub-live-1b:8000";
    let w1b = ready_worker(url1b, "live-join-1");
    let id1b = worker_id(&*w1b);
    let list1b: Arc<[Arc<dyn Worker>]> = Arc::from([w1b]);

    let mask = Arc::new(AtomicU8::new(PANIC_METADATA));
    let w_panic = panicking_reads_with(
        ready_worker("http://join-sub-panic-2:8000", "live-join-1"),
        Arc::clone(&mask),
        on_drop,
    );
    let id_panic = worker_id(&*w_panic);
    let list_panic: Arc<[Arc<dyn Worker>]> = Arc::from([w_panic]);

    let mut open1 = one_rank_load_reqs_only(0, 0.0, 0.0);
    open1.sampled_at = Some(at1);
    let mut open1b = one_rank_load_reqs_only(0, 0.0, 0.0);
    open1b.sampled_at = Some(at1);
    let loads_open = Arc::new(LoadSnapshot::from_loads_for_test(vec![
        (url1.to_owned(), open1),
        (url1b.to_owned(), open1b),
    ]));

    let armed = Arc::new(AtomicBool::new(true));
    let writer_armed = Arc::clone(&armed);
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || PanicOnRetired {
            armed: Arc::clone(&writer_armed),
            buf: String::new(),
        })
        .finish();
    let woke_tickets = Arc::new(AtomicBool::new(false));

    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _kept = subscribe(subscriber);
        let mut guard = WakeGuard {
            deferred: super::DeferredDrops::default(),
            woke: Arc::clone(&woke_tickets),
        };
        let pools = [
            Some((0, (&list1b, None, &[id1b][..], None, 0))),
            Some((1, (&list_panic, None, &[id_panic][..], None, 0))),
        ];
        let _ = admitted.staffed_into_pools(
            &lim1,
            &pools,
            Some(&loads_open),
            (&clock, at1, false),
            &mut guard.deferred,
            (|_| true, |_| {}),
        );
    }));
    assert!(
        unwound.is_err(),
        "join_panic must propagate out of staffed_into_pools"
    );
    assert_eq!(
        reentered.load(SeqCst),
        0,
        "join_panic payload must survive inside unwound rather than being replaced by say_retired"
    );
    drop(unwound);
    assert!(
        !armed.load(SeqCst),
        "panicking tracing subscriber must have run during retirement logging"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "join_panic payload must never drop while kept is locked"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "join_panic payload destructor must re-enter admitted cleanly after kept unlocks"
    );
    assert!(
        woke_tickets.load(SeqCst),
        "pending ticket wake handoff must not be skipped on say_retired subscriber panic"
    );
    assert_eq!(admitted.retained_rooms(), (1, 1, 1));

    // Also verify non-join-panic subscriber unwind still runs pending ticket wakes outside kept.
    let w2 = ready_worker("http://join-sub-stale-2:8000", "stale-join-2");
    let id2 = worker_id(&*w2);
    let list2: Arc<[Arc<dyn Worker>]> = Arc::from([w2]);
    let lim2 = admitted.load_limits(0, "stale-join-2").expect("room 2");
    let at2 = now + Duration::from_secs(2);
    admitted.staffed(&lim2, 0, (&list2, &[id2], None), None, &clock, at2);
    drop((list2, lim2));

    let mut over2 = one_rank_load_reqs_only(10, 0.0, 0.0);
    over2.sampled_at = Some(at2);
    let mut over2b = one_rank_load_reqs_only(10, 0.0, 0.0);
    over2b.sampled_at = Some(at2);
    let loads_over2 = LoadSnapshot::from_loads_for_test(vec![
        (url1.to_owned(), over2),
        (url1b.to_owned(), over2b),
    ]);
    admitted.reported(&loads_over2, &clock, at2);

    let url1c = "http://join-sub-live-1c:8000";
    let w1c = ready_worker(url1c, "live-join-1");
    let id1c = worker_id(&*w1c);
    let list1c: Arc<[Arc<dyn Worker>]> = Arc::from([w1c]);
    let at3 = now + Duration::from_secs(3);
    let mut open3 = one_rank_load_reqs_only(0, 0.0, 0.0);
    open3.sampled_at = Some(at3);
    let mut open3b = one_rank_load_reqs_only(0, 0.0, 0.0);
    open3b.sampled_at = Some(at3);
    let mut open3c = one_rank_load_reqs_only(0, 0.0, 0.0);
    open3c.sampled_at = Some(at3);
    let loads_open3 = Arc::new(LoadSnapshot::from_loads_for_test(vec![
        (url1.to_owned(), open3),
        (url1b.to_owned(), open3b),
        (url1c.to_owned(), open3c),
    ]));

    let armed2 = Arc::new(AtomicBool::new(true));
    let writer_armed2 = Arc::clone(&armed2);
    let subscriber2 = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || PanicOnRetired {
            armed: Arc::clone(&writer_armed2),
            buf: String::new(),
        })
        .finish();
    let woke2 = Arc::new(AtomicBool::new(false));
    let unwound2 = catch_unwind(AssertUnwindSafe(|| {
        let _kept = subscribe(subscriber2);
        let mut guard = WakeGuard {
            deferred: super::DeferredDrops::default(),
            woke: Arc::clone(&woke2),
        };
        let pools = [Some((0, (&list1c, None, &[id1c][..], None, 0)))];
        let _ = admitted.staffed_into_pools(
            &lim1,
            &pools,
            Some(&loads_open3),
            (&clock, at3, false),
            &mut guard.deferred,
            (|_| true, |_| {}),
        );
    }));
    assert!(
        unwound2.is_err(),
        "say_retired subscriber panic must propagate from DeferredDrops outside kept"
    );
    assert!(!armed2.load(SeqCst));
    assert!(
        woke2.load(SeqCst),
        "pending ticket wake must run before deferred say_retired unwinds"
    );
    drop((list1, list1b, list1c, lim1));
}

#[test]
fn panicking_subscriber_on_edge_warn_still_publishes_latches_and_wakes_other_pool_tickets() {
    use std::{
        io,
        panic::{catch_unwind, panic_any, AssertUnwindSafe},
        sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    };

    use super::BandTerms;

    struct SubPanicPayload {
        admitted: Arc<Admitted>,
        saw_locked: Arc<AtomicBool>,
        reentered: Arc<AtomicUsize>,
    }

    impl Drop for SubPanicPayload {
        fn drop(&mut self) {
            if self.admitted.kept.is_locked() {
                self.saw_locked.store(true, SeqCst);
                return;
            }
            let _ = self.admitted.retained_rooms();
            self.reentered.fetch_add(1, SeqCst);
        }
    }

    struct PanicOnEmptyWarn {
        armed: Arc<AtomicBool>,
        buf: String,
        admitted: Arc<Admitted>,
        saw_locked: Arc<AtomicBool>,
        reentered: Arc<AtomicUsize>,
    }

    impl io::Write for PanicOnEmptyWarn {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.armed.load(SeqCst) {
                self.buf.push_str(&String::from_utf8_lossy(bytes));
                if self.buf.contains("counts no worker") {
                    self.armed.store(false, SeqCst);
                    panic_any(SubPanicPayload {
                        admitted: Arc::clone(&self.admitted),
                        saw_locked: Arc::clone(&self.saw_locked),
                        reentered: Arc::clone(&self.reentered),
                    });
                }
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct WakeGuard {
        deferred: super::DeferredDrops,
        woke: Arc<AtomicBool>,
    }

    impl Drop for WakeGuard {
        fn drop(&mut self) {
            let drops = std::mem::take(&mut self.deferred);
            let woke = Arc::clone(&self.woke);
            drops.finish(|| {
                woke.store(true, SeqCst);
            });
        }
    }

    let entries = BandEntries::of([BandTerms {
        bands: (i32::MIN, -1),
        queue_timeout_ms: 1000,
        queue_size: 4,
        ..BandTerms::default()
    }]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 1000,
        queue_size: 4,
        retry_after_s: (1, 2),
        entries,
    };
    let mut admitted = Admitted::new(1);
    let rule = queued_and_sent(4.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let admitted = Arc::new(admitted);
    let clock = Arc::new(DecisionClock::new());
    let now = Instant::now();

    // Room 0 (known[0]): healthy pool that will transition directly to an empty list and emit WARN.
    let url0 = "http://edge-panic-empty-0:8000";
    let w0 = ready_worker(url0, "edge-empty-0");
    let id0 = worker_id(&*w0);
    let list0: Arc<[Arc<dyn Worker>]> = Arc::from([w0]);
    let lim0 = admitted.load_limits(0, "edge-empty-0").expect("room 0");
    let mut rep0 = one_rank_load_reqs_only(1, 0.0, 0.0);
    rep0.sampled_at = Some(now);
    let loads0 = LoadSnapshot::from_loads_for_test(vec![(url0.to_owned(), rep0)]);
    admitted.staffed(&lim0, 0, (&list0, &[id0], None), Some(&loads0), &clock, now);

    // Room 1 (known[1]): overloaded pool with a waiting ticket that will reopen on the same pass.
    let url1 = "http://edge-panic-reopen-1:8000";
    let w1 = ready_worker(url1, "edge-reopen-1");
    let id1 = worker_id(&*w1);
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([w1]);
    let lim1 = admitted.load_limits(0, "edge-reopen-1").expect("room 1");
    let mut over1 = one_rank_load_reqs_only(10, 0.0, 0.0);
    over1.sampled_at = Some(now);
    let loads_over1 = LoadSnapshot::from_loads_for_test(vec![(url1.to_owned(), over1)]);
    admitted.staffed(
        &lim1,
        0,
        (&list1, &[id1], None),
        Some(&loads_over1),
        &clock,
        now,
    );
    assert!(
        !lim1.open_at(0),
        "room 1 must start closed before the reopening pass"
    );
    lim1.waits(true);

    // Replace room 0's healthy list with an empty list while room 1 reopens in the same pass.
    drop(list0);
    let empty0: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    let at1 = now + Duration::from_secs(1);
    let mut open1 = one_rank_load_reqs_only(0, 0.0, 0.0);
    open1.sampled_at = Some(at1);
    let loads_open1 = Arc::new(LoadSnapshot::from_loads_for_test(vec![(
        url1.to_owned(),
        open1,
    )]));

    let armed = Arc::new(AtomicBool::new(true));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let writer_armed = Arc::clone(&armed);
    let writer_admitted = Arc::clone(&admitted);
    let writer_locked = Arc::clone(&saw_locked);
    let writer_reentered = Arc::clone(&reentered);
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || PanicOnEmptyWarn {
            armed: Arc::clone(&writer_armed),
            buf: String::new(),
            admitted: Arc::clone(&writer_admitted),
            saw_locked: Arc::clone(&writer_locked),
            reentered: Arc::clone(&writer_reentered),
        })
        .finish();

    let woke_tickets = Arc::new(AtomicBool::new(false));
    let committed = Arc::new(AtomicBool::new(false));
    let commit_flag = Arc::clone(&committed);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _kept = subscribe(subscriber);
        let mut guard = WakeGuard {
            deferred: super::DeferredDrops::default(),
            woke: Arc::clone(&woke_tickets),
        };
        let pools = [Some((0, (&empty0, None, &[][..], None, 0)))];
        let (woke, faults) = admitted.staffed_into_pools(
            &lim0,
            &pools,
            Some(&loads_open1),
            (&clock, at1, false),
            &mut guard.deferred,
            (
                |_| true,
                |_| {
                    commit_flag.store(true, SeqCst);
                },
            ),
        );
        lim1.waits(false);
        let reopened_before_drop = lim1.open_at(0);
        let deferred_faults = guard.deferred.faults();
        (woke, faults, deferred_faults, reopened_before_drop)
    }));

    let (woke, faults, deferred_faults, reopened_before_drop) =
        unwound.expect("caught edge-log subscriber panic must not abort staffed_into_pools");
    assert!(
        !armed.load(SeqCst),
        "panicking subscriber must fire on room 0's healthy-to-empty WARN"
    );
    assert!(
        woke,
        "staffed_into_pools must still report reopened pool despite edge-log subscriber panic"
    );
    assert_eq!(
        faults, 1,
        "edge-log subscriber panic must increment faults accounting"
    );
    assert_eq!(
        deferred_faults, 1,
        "deferred payloads must record the caught edge-log subscriber fault"
    );
    assert!(
        reopened_before_drop,
        "other room's latch must be published open before WakeGuard drops"
    );
    assert!(
        woke_tickets.load(SeqCst),
        "other pool's pending ticket wake handoff must run despite edge-log subscriber panic"
    );
    assert!(
        lim1.open_at(0),
        "other room's latch must remain published open after WakeGuard drops"
    );
    assert!(
        committed.load(SeqCst),
        "join commit must complete despite edge-log subscriber panic"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "edge-log subscriber panic payload must never drop while kept is locked"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "deferred subscriber panic payload destructor must re-enter admitted cleanly after kept unlocks"
    );
    drop((empty0, lim0, list1, lim1));
}

#[test]
fn swept_as_defers_only_previously_staffed_rooms_outside_asked() {
    use super::{BandTerms, DeferredDrops};

    for early in [false, true] {
        let entries = BandEntries::of([BandTerms {
            bands: (i32::MIN, -1),
            queue_timeout_ms: 1000,
            queue_size: 4,
            ..BandTerms::default()
        }]);
        let hold = Hold {
            enforce: true,
            share: 1.0,
            queue_timeout_ms: 1000,
            queue_size: 4,
            retry_after_s: (1, 2),
            entries,
        };
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "batch",
            (i32::MIN, -1),
            vec![queued_and_sent(4.0)],
            hold,
            [0],
        );
        let clock = DecisionClock::new();
        let now = Instant::now();

        let asked_worker = ready_worker("http://swept-asked-w0:8000", "asked-model");
        let asked_id = worker_id(&*asked_worker);
        let asked_list: Arc<[Arc<dyn Worker>]> = Arc::from([asked_worker]);
        let asked_lim = admitted.load_limits(0, "asked-model").expect("asked room");
        let asked_num = asked_lim.number();
        let mut drops = DeferredDrops::default();
        let _ = admitted.staffed_into_pools(
            &asked_lim,
            &[Some((0, (&asked_list, None, &[asked_id], None, 0)))],
            None,
            (&clock, now, true),
            &mut drops,
            (|_| true, |_| {}),
        );
        drop((asked_lim, asked_list, drops));

        let (models, asked) = admitted.models(true);
        assert!(models.contains("asked-model"));
        assert!(asked.contains(&asked_num));

        let new_worker = ready_worker("http://swept-new-w0:8000", "new-model");
        let new_id = worker_id(&*new_worker);
        let new_list: Arc<[Arc<dyn Worker>]> = Arc::from([new_worker]);
        let new_lim = admitted.load_limits(0, "new-model").expect("new room");
        let mut drops = DeferredDrops::default();
        let _ = admitted.staffed_into_pools(
            &new_lim,
            &[Some((0, (&new_list, None, &[new_id], None, 0)))],
            None,
            (&clock, now, true),
            &mut drops,
            (|_| true, |_| {}),
        );
        drop((new_lim, new_list, drops));

        let unstaffed_list: Arc<[Arc<dyn Worker>]> = Arc::from([]);
        let unstaffed_lim = admitted
            .load_limits(0, "unstaffed-model")
            .expect("unstaffed room");
        let mut drops = DeferredDrops::default();
        let _ = admitted.staffed_into_pools(
            &unstaffed_lim,
            &[Some((0, (&unstaffed_list, None, &[], None, 0)))],
            None,
            (&clock, now, true),
            &mut drops,
            (|_| true, |_| {}),
        );
        drop((unstaffed_lim, unstaffed_list, drops));

        let (deferred, faults) = admitted.swept_as(early, Some(&asked), &clock, now);
        assert_eq!(faults, 0);
        drop(deferred);
        assert_eq!(
            admitted.retained_rooms(),
            (1, 1, 1),
            "early: {early}: only unasked staffed room survives"
        );
        assert!(admitted.published_room(0, "asked-model").is_none());
        assert!(admitted.published_room(0, "unstaffed-model").is_none());
        assert!(admitted.published_room(0, "new-model").is_some());

        let (deferred, faults) = admitted.swept_as(early, None, &clock, now);
        assert_eq!(faults, 0);
        drop(deferred);
        assert_eq!(
            admitted.retained_rooms(),
            (0, 0, 0),
            "early: {early}: None retires remaining staffed room unconditionally"
        );
    }
}
