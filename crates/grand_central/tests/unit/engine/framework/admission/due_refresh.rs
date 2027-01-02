//! A request's refresh restates only the workers whose bound ran out.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    io::Write as _,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            AtomicU8,
            Ordering::{Relaxed, SeqCst},
        },
        Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    test_support::{
        panicking_reads, ready_worker, WorkerMonitor, WorkerRegistry, PANIC_ROUTING_STATE,
    },
    worker::{LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot, WorkerStatus},
};

use super::{
    super::Workers, load_limit, look, worker_id, Admitted, DecisionClock, Hold, IncrementalSink,
    LoadLimitRule, LoadLimits, SignalSample, COUNT_ONLY, QUEUED,
};
use crate::{
    engine::{records::WorkerVerdict, view::Role},
    load::signals::SignalColumn,
    stages::cost_terms::CostTerm,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

type StepHook = Box<dyn FnMut()>;

thread_local! {
    static VISITS: Cell<usize> = const { Cell::new(0) };
    static STANDING_STEP: RefCell<Option<StepHook>> = RefCell::new(None);
    static VERDICT_SEQ_STEP: RefCell<Option<StepHook>> = RefCell::new(None);
    static REFUSES_STEP: RefCell<Option<StepHook>> = RefCell::new(None);
}

pub(in crate::engine::framework::admission) fn count_visit() {
    VISITS.with(|count| count.set(count.get() + 1));
}

pub(in crate::engine::framework::admission) fn run_standing_step(hook: bool) {
    if !hook {
        return;
    }
    let hook = STANDING_STEP.with(|slot| slot.borrow_mut().take());
    if let Some(mut f) = hook {
        f();
        STANDING_STEP.with(|slot| {
            let mut dst = slot.borrow_mut();
            if dst.is_none() {
                *dst = Some(f);
            }
        });
    }
}

pub(in crate::engine::framework::admission) fn run_verdict_seq_step() {
    let hook = VERDICT_SEQ_STEP.with(|slot| slot.borrow_mut().take());
    if let Some(mut f) = hook {
        f();
    }
}

pub(crate) fn at_refuses_step(step: impl FnMut() + 'static) {
    REFUSES_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

pub(crate) fn clear_refuses_step() {
    REFUSES_STEP.with(|slot| *slot.borrow_mut() = None);
}

pub(crate) fn run_refuses_step() {
    let hook = REFUSES_STEP.with(|slot| slot.borrow_mut().take());
    if let Some(mut f) = hook {
        f();
    }
}

fn visits(pass: impl FnOnce()) -> usize {
    VISITS.with(|count| count.set(0));
    pass();
    VISITS.with(Cell::get)
}

/// One admission of two load limits: `held` is read beside the sends and so holds the queue,
/// `brief` alone and so only keeps a worker out.
struct Fleet {
    admitted: Admitted,
    clock: DecisionClock,
    monitor: Arc<WorkerMonitor>,
    start: Instant,
}

impl Fleet {
    fn of(workers: &[Arc<dyn Worker>], [brief, held]: [Duration; 2], hold: Hold) -> Self {
        let registry = Arc::new(WorkerRegistry::new());
        for worker in workers {
            assert!(registry.register(Arc::clone(worker)).is_some());
        }
        let good_for = |age: Duration| u32::try_from(age.as_millis()).ok();
        let columns = [
            SignalColumn::new("brief", "tokens", 0, good_for(brief)),
            SignalColumn::new("held", "tokens", 1, good_for(held)),
        ];
        let mut admitted = Admitted::new(1);
        admitted.name_signals(&columns);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
        let [brief, held] = columns.map(|column| [(column, 1.0)].into_iter().collect());
        let queue = LoadLimitRule {
            signals: held,
            ..load_limit(&terms, 5.0, Some(&tally))
        };
        let side = LoadLimitRule {
            signals: brief,
            ..load_limit(&[], 5.0, None)
        };
        admitted.admit("pool", (i32::MIN, -1), vec![queue, side], hold, [0]);
        Self {
            admitted,
            clock: DecisionClock::new(),
            monitor: Arc::new(WorkerMonitor::with_sink(
                registry,
                Arc::new(IncrementalSink),
                60,
                false,
                false,
            )),
            start: Instant::now(),
        }
    }

    fn list(
        &self,
        model: &str,
        workers: &[Arc<dyn Worker>],
        at: Instant,
    ) -> (Arc<LoadLimits>, Workers) {
        let limits = self.admitted.load_limits(0, model).expect("an admission");
        let list: Workers = workers.into();
        let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
        let loads = self.monitor.load_snapshot();
        let listed = (&list, &*ids, None);
        self.admitted
            .staffed(&limits, 0, listed, Some(&loads), &self.clock, at);
        (limits, list)
    }

    /// A pushed report of an HTTP worker is dated 20 ms before it came.
    fn report<'a>(&self, workers: impl IntoIterator<Item = &'a Arc<dyn Worker>>, at: Instant) {
        let came = at + Duration::from_millis(20);
        for worker in workers {
            self.monitor
                .apply_pushed_load(worker, 0, &SignalSample(1, 1.0), came);
        }
        self.monitor.flush_pushed_for_test();
    }

    fn publish(&self, at: Instant) -> u64 {
        self.admitted
            .reported(&self.monitor.load_snapshot(), &self.clock, at)
    }

    fn refresh(&self, at: Instant) -> bool {
        self.admitted.refresh(&self.clock, at).0
    }

    fn through(&self) -> u64 {
        self.admitted.valid_through.load(Relaxed)
    }

    fn sweep(&self, early: bool, at: Instant) -> u64 {
        self.admitted.swept_as(early, None, &self.clock, at).1
    }

    fn bound_of(&self, worker: &Arc<dyn Worker>) -> u64 {
        self.admitted.kept.lock().workers[&(worker_id(&**worker), 0)].valid_through
    }

    /// How many workers a refresh at `at` is to visit, if one runs, and how many are held.
    fn to_visit(&self, at: Instant) -> Option<(usize, usize)> {
        let over = |bound| bound == 0 || bound < self.clock.micros(at);
        let kept = self.admitted.kept.lock();
        let bounds = kept.workers.values().map(|held| held.valid_through);
        let due = bounds.filter(|&bound| over(bound)).count();
        over(self.through()).then_some((due, kept.workers.len()))
    }

    /// The slow recount, for behind any pass, ended or unwound: the index has each worker whose
    /// bound is finite, at that bound, and no other entry.
    fn assert_index_is_exact(&self, behind: &str) {
        let kept = self.admitted.kept.lock();
        let bounds = kept
            .workers
            .iter()
            .map(|(key, held)| (held.valid_through, *key));
        let finite: BTreeSet<_> = bounds.filter(|entry| entry.0 != u64::MAX).collect();
        assert_eq!(kept.expiries, finite, "the index {behind}");
    }

    /// For behind a pass that ended.
    fn assert_first_bound_is_published(&self, behind: &str) {
        let kept = self.admitted.kept.lock();
        let first = kept.workers.values().map(|held| held.valid_through).min();
        assert_eq!(self.through(), first.unwrap_or(u64::MAX), "{behind}");
    }
}

/// What a pass runs into: a worker whose reads panic, and a panic of its own at a later look.
struct Trouble<'a> {
    faulty: Option<&'a AtomicU8>,
    unwinds: Option<usize>,
}

/// The payload of the panic that a `Trouble` plants.
struct Planted;

impl Trouble<'_> {
    /// `None` where the planted panic ended the pass. Any other panic goes on.
    fn meets<T>(&self, pass: impl FnOnce() -> T) -> Option<T> {
        fn unwind_behind(looks: usize) {
            look::at_the_look(move || match looks.checked_sub(1) {
                Some(looks) => unwind_behind(looks),
                None => resume_unwind(Box::new(Planted)),
            });
        }
        if let Some(mask) = self.faulty {
            mask.store(PANIC_ROUTING_STATE, SeqCst);
        }
        if let Some(looks) = self.unwinds {
            unwind_behind(looks);
        }
        let ended = catch_unwind(AssertUnwindSafe(pass));
        look::at_the_look(|| {});
        if let Some(mask) = self.faulty {
            mask.store(0, SeqCst);
        }
        match ended {
            Ok(told) => Some(told),
            Err(panic) if panic.is::<Planted>() => None,
            Err(panic) => resume_unwind(panic),
        }
    }
}

const UNWINDS: Trouble<'static> = Trouble {
    faulty: None,
    unwinds: Some(0),
};

const SHORT: Duration = Duration::from_secs(2);
const LONG: Duration = Duration::from_secs(9);
const TICK: Duration = Duration::from_micros(1);
const ENFORCE: Hold = Hold {
    enforce: true,
    ..COUNT_ONLY
};

fn ready(name: &str, count: usize) -> Vec<Arc<dyn Worker>> {
    let url = |at| format!("http://{name}-{at}:8000");
    (0..count).map(|at| ready_worker(&url(at), name)).collect()
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_refresh_visits_only_the_due_worker_and_latches_only_its_rooms() {
    let (fresh, due) = (ready("fresh", 64), ready("due", 2));
    let all = [&*fresh, &*due].concat();
    let fleet = Fleet::of(&all, [LONG, SHORT], ENFORCE);
    let start = fleet.start;
    fleet.report(&fresh, start + Duration::from_secs(1));
    fleet.report([&due[0]], start);
    fleet.report([&due[1]], start + TICK);
    let (other, _others) = fleet.list("fresh", &fresh, start);
    let (left, _left) = fleet.list("left", &due[..1], start);
    let (right, _right) = fleet.list("right", &due[..1], start);
    let (next, _next) = fleet.list("next", &due[1..], start);
    fleet.publish(start);
    assert!([&other, &left, &right, &next].iter().all(|l| l.open()));

    let latches = || [&other, &next].map(|limits| limits.latch.load(Relaxed));
    let before = latches();
    let at_the_bound = start + SHORT;
    assert_eq!(visits(|| assert!(!fleet.refresh(at_the_bound))), 0);

    let past = at_the_bound + TICK;
    let visited = visits(|| assert!(!fleet.refresh(past)));
    assert_eq!(visited, 1, "one worker is past its bound, one stands at it");
    assert!(
        !left.open() && !right.open(),
        "both rooms of the due worker"
    );
    assert_eq!(latches(), before, "no other room is latched");
    assert_eq!(fleet.through(), fleet.clock.micros(start + TICK + SHORT));

    assert_eq!(visits(|| assert!(!fleet.refresh(past + TICK))), 1);
    assert!(!next.open() && other.open());
    fleet.assert_index_is_exact("behind the second worker's bound");
    fleet.assert_first_bound_is_published("behind the second worker's bound");
}

/// Two refreshes with no report and no sweep between: each visits the workers due by then.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_refresh_visits_the_due_workers_alone_however_many_were_due_ahead_of_it() {
    for due in [2, 3, 8, 9] {
        let workers = ready("many", 12);
        let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
        let start = fleet.start;
        let later = Duration::from_millis(1);
        fleet.report(&workers[..due], start);
        fleet.report(&workers[due..11], start + Duration::from_secs(1));
        fleet.report(&workers[11..], start + later);
        let (limits, _list) = fleet.list("many", &workers[..due], start);
        let (other, _other) = fleet.list("other", &workers[due..], start);
        fleet.publish(start);

        let past = start + SHORT + TICK;
        let first = visits(|| assert!(!fleet.refresh(past)));
        assert!(!limits.open() && other.open(), "{due}");
        let next = visits(|| assert!(!fleet.refresh(past + later)));
        assert_eq!((first, next), (due, 1));
        fleet.assert_index_is_exact("behind the second refresh");
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_publication_that_ends_late_behind_a_refresh_leaves_the_next_one_nothing() {
    let workers = ready("late", 9);
    let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
    let start = fleet.start;
    fleet.report(&workers[..3], start);
    fleet.report(&workers[3..8], start + Duration::from_secs(1));
    let (limits, _list) = fleet.list("late", &workers[..8], start);
    fleet.publish(start);
    let at_the_bound = start + SHORT;
    let past = at_the_bound + TICK;
    let first = visits(|| assert!(!fleet.refresh(past)));

    // It read the clock ahead of the refresh, and tells of a worker in no list.
    fleet.report([&workers[8]], at_the_bound);
    fleet.publish(at_the_bound);
    fleet.assert_index_is_exact("behind the late publication");
    fleet.assert_first_bound_is_published("behind the late publication");
    let latch = limits.latch.load(Relaxed);
    let next = visits(|| assert!(!fleet.refresh(past)));
    assert_eq!((first, next), (3, 0));
    assert_eq!(limits.latch.load(Relaxed), latch, "no refresh ran");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_publication_latches_no_other_room_where_more_workers_than_rooms_are_due() {
    let workers = ready("clustered", 5);
    let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
    let start = fleet.start;
    fleet.report(&workers[..3], start);
    fleet.report([&workers[3]], start + Duration::from_secs(1));
    let (due, _due) = fleet.list("due", &workers[..3], start);
    let (other, _other) = fleet.list("other", &workers[3..4], start);
    fleet.publish(start);
    let latch = other.latch.load(Relaxed);

    // It tells of a worker in no list.
    let past = start + SHORT + TICK;
    fleet.report([&workers[4]], past);
    assert_eq!(visits(|| assert_eq!(fleet.publish(past), 0)), 3);
    assert!(!due.open() && other.open());
    assert_eq!(other.latch.load(Relaxed), latch, "no worker of it was due");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_refresh_that_finds_its_due_worker_ready_again_reopens_the_room() {
    let workers = ready("back", 4);
    let fleet = Fleet::of(&workers, [SHORT, LONG], ENFORCE);
    let start = fleet.start;
    fleet.report(&workers[..1], start);
    fleet.report(&workers[1..], start + Duration::from_secs(1));
    workers[0].set_status(WorkerStatus::NotReady);
    let (limits, _list) = fleet.list("back", &workers[..1], start);
    let (_, _others) = fleet.list("others", &workers[1..], start);
    limits.waits(true);
    assert!(!limits.open());
    workers[0].set_status(WorkerStatus::Ready);
    let past = start + SHORT + TICK;
    let woken = visits(|| assert!(fleet.refresh(past), "the waiting ticket is woken"));
    assert_eq!(woken, 1);
    limits.waits(false);
    assert!(limits.open());
}

/// Every pass that writes a bound runs in a random order, two objects to an address. Some passes
/// meet a worker whose reads panic, some unwind part of the way through, and some read the clock
/// before the pass ahead of them did.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_index_of_bounds_holds_behind_every_pass() {
    const WORKERS: usize = 12;
    let masks = [(); 3].map(|()| Arc::new(AtomicU8::new(0)));
    let wrapped = || -> Vec<_> {
        let workers = ready("held", WORKERS).into_iter().enumerate();
        workers
            .map(|(at, worker)| panicking_reads(worker, Arc::clone(&masks[at % 3])))
            .collect()
    };
    let (first, second) = (wrapped(), wrapped());
    let fleet = Fleet::of(&first, [SHORT, LONG], ENFORCE);
    let mut seed = 0x9e37_79b9_u64;
    let mut roll = |below: usize| {
        seed = seed
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405);
        usize::try_from(seed >> 40).expect("24 bits") % below
    };
    let mut lists: [Option<Workers>; 3] = [None, None, None];
    let mut latest = fleet.start;
    let mut met: BTreeMap<String, usize> = BTreeMap::new();
    for step in 0..10_000 {
        let mut millis = |below| Duration::from_millis(u64::try_from(roll(below)).expect("small"));
        latest += millis(700);
        let behind_by = millis(4_000).saturating_sub(Duration::from_secs(3));
        let now = (latest - behind_by).max(fleet.start);
        if step == 9_500 {
            fleet.admitted.hear_no_report();
            fleet.assert_index_is_exact("behind the end of the reports");
        }
        let mask = &*masks[roll(3)];
        let trouble = Trouble {
            faulty: (roll(4) == 0).then_some(mask),
            unwinds: (roll(4) == 0).then(|| roll(3)),
        };
        let (pass, faults) = match roll(16) {
            0 | 1 => {
                fleet.report([(); 3].map(|()| &first[roll(WORKERS)]), now);
                ("a report", trouble.meets(|| fleet.publish(now)))
            }
            2 => {
                fleet.report(&first, now);
                ("a report", trouble.meets(|| fleet.publish(now)))
            }
            3..=12 => {
                let Some((due, held)) = fleet.to_visit(now) else {
                    continue;
                };
                let pass = if due > held / 4 {
                    "a refresh of many"
                } else {
                    "a refresh of few"
                };
                let mut faults = 0;
                let refresh = || visits(|| faults = fleet.admitted.refresh(&fleet.clock, now).1);
                let seen = trouble.meets(refresh);
                assert!(seen.is_none_or(|seen| seen == due), "{pass}: {seen:?}");
                (pass, seen.map(|_| faults))
            }
            13 => {
                let status = [WorkerStatus::Ready, WorkerStatus::NotReady][roll(2)];
                first[roll(WORKERS)].set_status(status);
                let early = roll(2) == 0;
                ("a sweep", trouble.meets(|| fleet.sweep(early, now)))
            }
            _ => {
                let pool = roll(lists.len());
                lists[pool] = None;
                let some = (0..WORKERS).filter_map(|at| match roll(4) {
                    0 => None,
                    1 => Some(Arc::clone(&second[at])),
                    _ => Some(Arc::clone(&first[at])),
                });
                let some: Vec<_> = some.collect();
                let room = format!("room-{pool}");
                lists[pool] = trouble.meets(|| fleet.list(&room, &some, now).1);
                ("a join", lists[pool].as_ref().map(|_| 0))
            }
        };
        let how = match faults {
            None => ", unwound",
            Some(0) => "",
            Some(_) => ", with a fault",
        };
        *met.entry(format!("{pass}{how}")).or_default() += 1;
        let behind = format!("behind {pass}{how}, step {step}");
        fleet.assert_index_is_exact(&behind);
        if faults.is_some() {
            fleet.assert_first_bound_is_published(&behind);
        }
    }
    for pass in [
        "a refresh of many",
        "a refresh of few",
        "a report",
        "a sweep",
        "a join",
    ] {
        let unwound = format!("{pass}, unwound");
        assert!(
            met.get(&unwound).is_some_and(|&n| n > 10),
            "{unwound}: {met:?}"
        );
    }
    for pass in ["a refresh of many", "a refresh of few"] {
        let faulty = format!("{pass}, with a fault");
        assert!(
            met.get(&faulty).is_some_and(|&n| n > 10),
            "{faulty}: {met:?}"
        );
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_refresh_that_unwinds_leaves_its_worker_to_the_next_one() {
    for ahead in [0, 9] {
        let workers = ready("unwound", ahead + 5);
        let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
        let start = fleet.start;
        let (ends, stays) = workers.split_at(ahead + 2);
        fleet.report(ends, start);
        fleet.report(stays, start + Duration::from_secs(1));
        let (due, _due) = fleet.list("due", ends, start);
        let (other, _other) = fleet.list("other", stays, start);
        fleet.publish(start);

        let past = start + SHORT + TICK;
        let unwinds = Trouble {
            faulty: None,
            unwinds: Some(ahead),
        };
        let met = visits(|| assert!(unwinds.meets(|| fleet.refresh(past)).is_none()));
        assert_eq!(met, ahead + 1);
        fleet.assert_index_is_exact("behind the unwound refresh");
        assert!(due.open(), "the pass ended ahead of its latch");
        let latch = other.latch.load(Relaxed);

        assert_eq!(visits(|| _ = fleet.refresh(past)), 2);
        assert!(!due.open(), "the next request closes the room");
        assert_ne!(other.latch.load(Relaxed), latch, "and latches every room");
        fleet.assert_index_is_exact("behind the second refresh");
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_publication_that_unwinds_leaves_its_due_worker_to_the_next_one() {
    let workers = ready("told", 5);
    let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
    let start = fleet.start;
    fleet.report([&workers[0]], start);
    fleet.report(&workers[1..4], start + Duration::from_secs(1));
    let (due, _due) = fleet.list("due", &workers[..1], start);
    let (_, _others) = fleet.list("others", &workers[1..4], start);
    fleet.publish(start);

    // Each tells of the worker in no list, so only the index leads to the due one.
    let past = start + SHORT + TICK;
    fleet.report([&workers[4]], past);
    assert!(UNWINDS.meets(|| fleet.publish(past)).is_none());
    fleet.assert_index_is_exact("behind the unwound publication");
    assert!(due.open(), "the pass ended ahead of its latch");

    fleet.report([&workers[4]], past + TICK);
    assert_eq!(fleet.publish(past + TICK), 0);
    assert!(!due.open(), "the next publication closes the room");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_sweep_that_unwinds_behind_a_refresh_leaves_every_worker_to_the_next_one() {
    let workers = ready("swept", 4);
    let fleet = Fleet::of(&workers, [SHORT, LONG], ENFORCE);
    let (start, second) = (fleet.start, Duration::from_secs(1));
    fleet.report([&workers[0]], start);
    fleet.report(&workers[1..], start + second);
    let (_, _list) = fleet.list("swept", &workers[..1], start);
    let (_, _others) = fleet.list("others", &workers[1..], start);
    fleet.publish(start);
    let first = start + second + SHORT + TICK;
    assert_eq!(visits(|| assert!(!fleet.refresh(first))), 4);

    // The admission reads sends, so the sweep restates every worker and unwinds at the first.
    assert!(UNWINDS.meets(|| fleet.sweep(false, first)).is_none());
    fleet.assert_index_is_exact("behind the unwound sweep");
    let second_ends = fleet.clock.micros(start + LONG);
    assert_eq!(fleet.bound_of(&workers[0]), second_ends);

    let past = start + LONG + TICK;
    assert_eq!(visits(|| _ = fleet.refresh(past)), 1);
    let bound = fleet.bound_of(&workers[0]);
    assert_eq!(
        bound,
        u64::MAX,
        "the refresh found it: no signal of it stands"
    );
    fleet.assert_index_is_exact("behind the refresh after the sweep");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_worker_that_leaves_behind_a_refresh_is_not_due_at_the_next_one() {
    let workers = ready("left", 8);
    let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
    let start = fleet.start;
    fleet.report(&workers[..3], start);
    fleet.report([&workers[3]], start + TICK);
    fleet.report(&workers[4..], start + Duration::from_secs(1));
    let (_, leaves) = fleet.list("leaves", &workers[..3], start);
    let (_, _stays) = fleet.list("stays", &workers[3..], start);
    fleet.publish(start);
    let past = start + SHORT + TICK;
    assert_eq!(visits(|| assert!(!fleet.refresh(past))), 3);

    drop(leaves);
    let (_, _nobody) = fleet.list("leaves", &[], past);
    let next = visits(|| assert!(!fleet.refresh(past + TICK)));
    assert_eq!(next, 1, "one worker of the five that stay is due");
    fleet.assert_index_is_exact("behind the second refresh");
}

/// `SMG_REFRESH_CELL` picks one cell, as `2048 half next`, for an instruction count.
#[tokio::test(flavor = "current_thread", start_paused = true)]
#[ignore = "a measurement for the Performance table, run by name"]
async fn cost_of_a_refresh_by_fleet_size_and_due_workers() {
    let mut out = std::io::stdout();
    let only = std::env::var("SMG_REFRESH_CELL").ok();
    let repeats = std::env::var("SMG_REFRESH_REPEATS").ok();
    let repeats: u32 = repeats.and_then(|v| v.parse().ok()).unwrap_or(101);
    let later = Duration::from_secs(3_000);
    for size in [8, 512, 2048] {
        for (due_name, due) in [
            ("one", 1),
            ("quarter", size / 4),
            ("third", size / 3),
            ("half", size / 2),
            ("all", size),
        ] {
            for (then, ages) in [("none", [SHORT, SHORT]), ("next", [SHORT, later])] {
                let cell = format!("{size} {due_name} {then}");
                if only.as_ref().is_some_and(|only| *only != cell) {
                    continue;
                }
                let workers = ready("cost", size);
                let fleet = Fleet::of(&workers, ages, COUNT_ONLY);
                let mut now = fleet.start;
                let rooms = workers.chunks(8).enumerate();
                let lists: Vec<_> = rooms
                    .map(|(at, some)| fleet.list(&format!("cost-{at}"), some, now))
                    .collect();
                let mut took = Vec::new();
                for _ in 0..repeats {
                    now += Duration::from_secs(5);
                    fleet.report(&workers[due..], now + Duration::from_secs(1));
                    fleet.report(&workers[..due], now);
                    fleet.publish(now);
                    now += SHORT + TICK;
                    let began = Instant::now();
                    let reopened = std::hint::black_box(fleet.refresh(now));
                    took.push(began.elapsed());
                    assert!(!reopened);
                    assert!(fleet.through() > fleet.clock.micros(now));
                }
                took.sort_unstable();
                let (low, mid) = (took[took.len() / 10], took[took.len() / 2]);
                writeln!(out, "REFRESH | {cell} | median {mid:?} | 10th {low:?}").expect("stdout");
                drop(lists);
            }
        }
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn failed_expiry_refresh_keeps_expired_worker_closed_and_does_not_wake_tickets() {
    let mask = Arc::new(AtomicU8::new(0));
    let worker = panicking_reads(
        ready_worker("http://fail-exp-0:8000", "m"),
        Arc::clone(&mask),
    );
    let workers = [worker];
    let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
    let start = fleet.start;
    fleet.report(&workers, start);
    let (limits, _list) = fleet.list("m", &workers, start);
    fleet.publish(start);
    assert!(limits.open());
    limits.waits(true);

    let past = start + SHORT + TICK;
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let (reopened, faults) = fleet.admitted.refresh_batch(&fleet.clock, past);
    mask.store(0, SeqCst);
    assert_eq!(faults, 1, "worker_ready panic is counted");
    assert!(
        !reopened,
        "failed expiry refresh must not wake waiting ticket against stale capacity"
    );
    limits.waits(false);
    assert!(
        !limits.open(),
        "failed expiry refresh must close expired worker's room"
    );
    assert!(
        limits.refuses_one(),
        "failed expiry refresh must mark expired worker refused"
    );
    fleet.assert_index_is_exact("behind failed expiry refresh");
}

struct AgedSample(f64, Option<u32>);

impl LoadRecord for AgedSample {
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
            values: vec![
                NamedValue {
                    name: "brief".into(),
                    unit: "tokens".into(),
                    value: self.0,
                    age_ms: self.1,
                },
                NamedValue {
                    name: "held".into(),
                    unit: "tokens".into(),
                    value: 0.0,
                    age_ms: None,
                },
            ],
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
async fn standing_vetoes_worker_across_shrink_then_overload_restate_race() {
    let workers = ready("race", 1);
    let fleet = Fleet::of(
        &workers,
        [Duration::from_secs(2), Duration::from_secs(2)],
        ENFORCE,
    );
    let start = fleet.start;
    let id = worker_id(&*workers[0]);
    let t_init = start + Duration::from_secs(2);
    fleet
        .monitor
        .apply_pushed_load(&workers[0], 0, &AgedSample(6.0, None), t_init);
    fleet.monitor.flush_pushed_for_test();
    let (limits, _list) = fleet.list("race", &workers, t_init);
    fleet.publish(t_init);
    let member = fleet
        .admitted
        .member_of(&limits, 0, (id, 0))
        .expect("member");
    let now = start + Duration::from_secs(3);
    let now_us = fleet.clock.micros(now);
    assert!(member.valid_through.load(SeqCst) > now_us);

    let verdicts = fleet
        .admitted
        .verdicts(&limits, Some(-100))
        .for_request(0, 0)
        .at(&fleet.clock, now);

    // First restate shrinks valid_through to 2.6 s and clears overload; second extends to 5 s with overload.
    let shrink_at = start + Duration::from_millis(2_500);
    fleet
        .monitor
        .apply_pushed_load(&workers[0], 0, &AgedSample(1.0, Some(1_900)), shrink_at);
    fleet.monitor.flush_pushed_for_test();
    let shrink_snap = fleet.monitor.load_snapshot();

    let extend_at = start + Duration::from_secs(3);
    fleet
        .monitor
        .apply_pushed_load(&workers[0], 0, &AgedSample(6.0, None), extend_at);
    fleet.monitor.flush_pushed_for_test();
    let extend_snap = fleet.monitor.load_snapshot();

    let mut step = 0_usize;
    let admitted = &fleet.admitted;
    let clock = &fleet.clock;
    let lim_ref = &limits;
    let mem_ref = &member;
    let result = thread::scope(|s| {
        let (p0, c0) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)));
        let (p1, c1) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)));
        let (p0_w, c0_w, p1_w, c1_w) = (
            Arc::clone(&p0),
            Arc::clone(&c0),
            Arc::clone(&p1),
            Arc::clone(&c1),
        );
        let writer = s.spawn(move || {
            p0_w.wait();
            admitted.reported(&shrink_snap, clock, shrink_at);
            assert!(
                mem_ref.valid_through.load(SeqCst) < now_us,
                "shrink report must shorten valid_through past now"
            );
            assert!(!lim_ref.refuses_one(), "shrink report clears overload");
            c0_w.wait();
            p1_w.wait();
            admitted.reported(&extend_snap, clock, extend_at);
            assert!(
                mem_ref.valid_through.load(SeqCst) > now_us,
                "extend report must move valid_through beyond now"
            );
            assert!(lim_ref.refuses_one(), "extend report restores overload");
            c1_w.wait();
        });
        STANDING_STEP.with(move |slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                match step {
                    0 => {
                        p0.wait();
                        c0.wait();
                    }
                    1 => {
                        p1.wait();
                        c1.wait();
                    }
                    _ => {}
                }
                step += 1;
            }));
        });
        let ans = verdicts.overloaded(Role::Single, (id, 0));
        STANDING_STEP.with(|slot| *slot.borrow_mut() = None);
        writer.join().expect("writer thread");
        ans
    });
    assert_eq!(
        result,
        Some(true),
        "verdict_seq must retry across shrink-clear then overload-extend restates"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn restate_contention_does_not_shed_fitting_request() {
    for expiring in [false, true] {
        let workers = ready("contend", 1);
        let id = worker_id(&*workers[0]);
        let reg = Arc::new(WorkerRegistry::new());
        assert!(reg.register(Arc::clone(&workers[0])).is_some());
        let mon = Arc::new(WorkerMonitor::with_sink(
            reg,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let mut admitted = Admitted::new(1);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
        rule.request_terms.prompt = 1.0;
        if expiring {
            let col = SignalColumn::new("held", "tokens", 0, Some(5_000));
            admitted.name_signals(std::slice::from_ref(&col));
            rule.signals = [(col, 1.0)].into_iter().collect();
        }
        admitted.admit("contend", (i32::MIN, -1), vec![rule], ENFORCE, [0]);
        let clock = DecisionClock::new();
        let start = Instant::now();
        let limits = admitted.load_limits(0, "m").expect("limits");
        let list: Workers = workers.as_slice().into();
        let ids = [id];
        mon.apply_pushed_load(
            &workers[0],
            0,
            &SignalSample(0, 1.0),
            start + Duration::from_millis(20),
        );
        mon.flush_pushed_for_test();
        let s0 = mon.load_snapshot();
        admitted.staffed(&limits, 0, (&list, &ids, None), Some(&s0), &clock, start);
        admitted.reported(&s0, &clock, start);

        mon.apply_pushed_load(
            &workers[0],
            0,
            &SignalSample(0, 2.0),
            start + Duration::from_millis(40),
        );
        mon.flush_pushed_for_test();
        let s1 = mon.load_snapshot();

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let (e_w, r_w) = (Arc::clone(&entered), Arc::clone(&release));
        let ans = thread::scope(|s| {
            let adm = &admitted;
            let clk = &clock;
            let writer = s.spawn(move || {
                VERDICT_SEQ_STEP.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        e_w.wait();
                        r_w.wait();
                    }));
                });
                adm.reported(&s1, clk, start + Duration::from_millis(20));
                VERDICT_SEQ_STEP.with(|slot| *slot.borrow_mut() = None);
            });
            entered.wait();
            let verdicts = adm
                .verdicts(&limits, Some(-100))
                .for_request(10, 0)
                .at(clk, start + Duration::from_millis(20));
            let res = if expiring {
                // Timed limit falls back to judging lock rather than shedding on contention.
                let started = Arc::new(Barrier::new(2));
                let s_r = Arc::clone(&started);
                let reader = s.spawn(move || {
                    s_r.wait();
                    verdicts.overloaded(Role::Single, (id, 0))
                });
                started.wait();
                thread::sleep(Duration::from_millis(5));
                release.wait();
                reader.join().expect("reader thread")
            } else {
                // Non-expiring request-sized limit answers immediately while writer stays paused.
                let out = verdicts.overloaded(Role::Single, (id, 0));
                release.wait();
                out
            };
            writer.join().expect("writer thread");
            res
        });
        assert_eq!(
            ans,
            Some(false),
            "expiring={expiring}: paused restate must not report overload on a fitting request"
        );
    }
}
