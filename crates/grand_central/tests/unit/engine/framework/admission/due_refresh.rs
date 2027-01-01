//! A request's refresh restates only the workers whose bound ran out.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::Write as _,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            AtomicU8,
            Ordering::{Relaxed, SeqCst},
        },
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    test_support::{
        panicking_reads, ready_worker, WorkerMonitor, WorkerRegistry, PANIC_ROUTING_STATE,
    },
    worker::WorkerStatus,
};

use super::{
    super::Workers, load_limit, look, worker_id, Admitted, DecisionClock, Hold, IncrementalSink,
    LoadLimitRule, LoadLimits, SignalSample, COUNT_ONLY, QUEUED,
};
use crate::{
    load::signals::SignalColumn,
    stages::cost_terms::CostTerm,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

thread_local! {
    static VISITS: Cell<usize> = const { Cell::new(0) };
    static STANDING_STEPS: RefCell<VecDeque<Box<dyn FnOnce()>>> = const { RefCell::new(VecDeque::new()) };
    static REFUSES_STEP: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(in crate::engine::framework::admission) fn count_visit() {
    VISITS.with(|count| count.set(count.get() + 1));
}

pub(in crate::engine::framework::admission) fn run_standing_step() {
    let step = STANDING_STEPS.with(|slot| slot.borrow_mut().pop_front());
    if let Some(step) = step {
        step();
    }
}

fn at_standing_step(step: impl FnOnce() + 'static) {
    STANDING_STEPS.with(|slot| {
        let mut q = slot.borrow_mut();
        q.clear();
        q.push_back(Box::new(step));
    });
}

fn push_standing_step(step: impl FnOnce() + 'static) {
    STANDING_STEPS.with(|slot| slot.borrow_mut().push_back(Box::new(step)));
}

fn clear_standing_step() {
    STANDING_STEPS.with(|slot| slot.borrow_mut().clear());
}

pub(crate) fn run_refuses_step() {
    let step = REFUSES_STEP.with(|slot| slot.borrow_mut().take());
    if let Some(step) = step {
        step();
    }
}

pub(crate) fn at_refuses_step(step: impl FnOnce() + 'static) {
    REFUSES_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

pub(crate) fn clear_refuses_step() {
    REFUSES_STEP.with(|slot| *slot.borrow_mut() = None);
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

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_refresh_processes_at_most_one_batch_per_call_and_leaves_the_rest_indexed() {
    use super::super::EXPIRY_BATCH;

    let total = EXPIRY_BATCH * 2 + 22;
    let workers = ready("batch", total);
    let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
    let start = fleet.start;
    fleet.report(&workers, start);
    let (limits, _list) = fleet.list("batch", &workers, start);
    fleet.publish(start);
    assert!(limits.open());

    let past = start + SHORT + TICK;
    let first = visits(|| assert!(!fleet.refresh(past)));
    assert_eq!(first, EXPIRY_BATCH);
    fleet.assert_index_is_exact("behind batch 1");
    fleet.assert_first_bound_is_published("behind batch 1");
    assert!(fleet.admitted.is_due(&fleet.clock, past));

    let second = visits(|| assert!(!fleet.refresh(past)));
    assert_eq!(second, EXPIRY_BATCH);
    fleet.assert_index_is_exact("behind batch 2");
    fleet.assert_first_bound_is_published("behind batch 2");
    assert!(fleet.admitted.is_due(&fleet.clock, past));

    let third = visits(|| assert!(!fleet.refresh(past)));
    assert_eq!(third, 22);
    fleet.assert_index_is_exact("behind batch 3");
    fleet.assert_first_bound_is_published("behind batch 3");
    assert!(!fleet.admitted.is_due(&fleet.clock, past));
    assert!(!limits.open());
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn hear_no_report_drains_in_bounded_batches_and_unvetoes_immediately() {
    use super::super::EXPIRY_BATCH;
    use crate::engine::{records::WorkerVerdict, view::Role};

    let total = EXPIRY_BATCH * 2 + 7;
    let workers = ready("hnr", total);
    let fleet = Fleet::of(&workers, [SHORT, LONG], ENFORCE);
    let start = fleet.start;
    fleet.report(&workers, start);
    let (limits, _list) = fleet.list("hnr", &workers, start);
    fleet.publish(start);
    let id0 = (worker_id(&*workers[0]), 0);

    let past = start + SHORT + TICK;
    let v_past = fleet
        .admitted
        .verdicts(&limits, Some(-100))
        .for_request(0, 0)
        .at(&fleet.admitted, &fleet.clock, past);
    assert_eq!(
        v_past.overloaded(Role::Single, id0),
        Some(true),
        "expired member must be vetoed in O(1) before refresh runs"
    );

    fleet.admitted.hear_no_report();
    let v_hnr = fleet
        .admitted
        .verdicts(&limits, Some(-100))
        .for_request(0, 0)
        .at(&fleet.admitted, &fleet.clock, past);
    assert_eq!(
        v_hnr.overloaded(Role::Single, id0),
        None,
        "hear_no_report takes effect immediately without waiting for refresh batches"
    );

    assert_eq!(visits(|| _ = fleet.refresh(past)), EXPIRY_BATCH);
    fleet.assert_index_is_exact("behind hear_no_report batch 1");
    assert_eq!(visits(|| _ = fleet.refresh(past)), EXPIRY_BATCH);
    fleet.assert_index_is_exact("behind hear_no_report batch 2");
    assert_eq!(visits(|| _ = fleet.refresh(past)), 7);
    fleet.assert_index_is_exact("behind hear_no_report batch 3");
    assert_eq!(fleet.through(), u64::MAX);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn hear_no_report_unmasks_overloaded_report_rule_beside_local_rule_before_refresh() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    let workers = ready("mixed", 1);
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&workers[0])).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let start = Instant::now();
    monitor.apply_pushed_load(
        &workers[0],
        0,
        &SignalSample(0, 10.0),
        start + Duration::from_millis(20),
    );
    monitor.flush_pushed_for_test();

    let col = SignalColumn::new("brief", "tokens", 0, Some(2_000));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&col));
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let local = load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally));
    let report = LoadLimitRule {
        signals: [(col, 1.0)].into_iter().collect(),
        ..load_limit(&[], 5.0, None)
    };
    admitted.admit(
        "mixed",
        (i32::MIN, -1),
        vec![local, report],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, "mixed").expect("admission");
    let list: Workers = workers.clone().into();
    let ids = [worker_id(&*workers[0])];
    let clock = DecisionClock::new();
    let snap = monitor.load_snapshot();
    admitted.staffed(
        &limits,
        0,
        (&list, &ids[..], None),
        Some(&snap),
        &clock,
        start,
    );
    admitted.reported(&snap, &clock, start);

    let key = (ids[0], 0);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .for_request(0, 0)
            .at(&admitted, &clock, start)
            .overloaded(Role::Single, key),
        Some(true)
    );
    admitted.hear_no_report();
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .for_request(0, 0)
            .at(&admitted, &clock, start + SHORT + TICK)
            .overloaded(Role::Single, key),
        Some(false),
        "report-reading rule must be masked immediately on hear_no_report before refresh runs"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn standing_vetoes_expired_worker_on_first_report_shrink_race() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    // First-report shrink (u64::MAX -> T1, UNREPORTED -> 0) while admitted.valid_through is u64::MAX.
    let workers = ready("shrink-first", 1);
    let fleet = Arc::new(Fleet::of(&workers, [SHORT, LONG], ENFORCE));
    let start = fleet.start;
    let (limits, _list) = fleet.list("shrink-first", &workers, start);
    assert_eq!(fleet.through(), u64::MAX);
    fleet.report(&workers, start);
    let key = (worker_id(&*workers[0]), 0);
    let past = start + SHORT + TICK;
    let verdicts = fleet
        .admitted
        .verdicts(&limits, Some(-100))
        .for_request(0, 0)
        .at(&fleet.admitted, &fleet.clock, past);
    let publisher = Arc::clone(&fleet);
    at_standing_step(move || {
        publisher.publish(start);
    });
    let verdict = verdicts.overloaded(Role::Single, key);
    clear_standing_step();
    assert_eq!(
        verdict,
        Some(true),
        "first-report shrink racing between R1 and R2 must still veto an already-expired worker"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn standing_vetoes_expired_worker_on_overload_clear_shrink_race() {
    use smg_worker::worker::{LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot};

    use crate::engine::{records::WorkerVerdict, view::Role};

    struct DatedBrief(f64, Option<u32>);

    impl LoadRecord for DatedBrief {
        fn age(&self) -> Duration {
            Duration::ZERO
        }
        fn telemetry(&self) -> LoadTelemetry {
            LoadTelemetry::all()
        }
        fn fields(&self) -> SchedulerLoadSnapshot {
            let stated = |name: &str, value, age_ms| NamedValue {
                name: name.into(),
                unit: "tokens".into(),
                value,
                age_ms,
            };
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                num_waiting_reqs: 1,
                values: vec![stated("brief", self.0, self.1), stated("held", 0.0, None)],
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

    // Shorter-lived signal clears overload (4s -> 2.6s, OVER -> 0) between R1 and R2.
    let workers = ready("shrink-over", 1);
    let fleet = Arc::new(Fleet::of(&workers, [SHORT, LONG], ENFORCE));
    let start = fleet.start;
    let (limits, _list) = fleet.list("shrink-over", &workers, start);
    let t1 = start + Duration::from_secs(2);
    fleet.monitor.apply_pushed_load(
        &workers[0],
        0,
        &DatedBrief(10.0, None),
        t1 + Duration::from_millis(20),
    );
    fleet.monitor.flush_pushed_for_test();
    fleet.publish(t1);
    let key = (worker_id(&*workers[0]), 0);
    assert_eq!(
        fleet
            .admitted
            .verdicts(&limits, Some(-100))
            .for_request(0, 0)
            .at(&fleet.admitted, &fleet.clock, t1)
            .overloaded(Role::Single, key),
        Some(true)
    );

    let t2 = t1 + Duration::from_millis(100);
    fleet.monitor.apply_pushed_load(
        &workers[0],
        0,
        &DatedBrief(0.0, Some(1_500)),
        t2 + Duration::from_millis(20),
    );
    fleet.monitor.flush_pushed_for_test();
    let r_now = start + Duration::from_millis(3_000);
    let verdicts = fleet
        .admitted
        .verdicts(&limits, Some(-100))
        .for_request(0, 0)
        .at(&fleet.admitted, &fleet.clock, r_now);
    let publisher = Arc::clone(&fleet);
    at_standing_step(move || {
        publisher.publish(t2);
    });
    let verdict = verdicts.overloaded(Role::Single, key);
    clear_standing_step();
    assert_eq!(
        verdict,
        Some(true),
        "shrink transition clearing overload between R1 and R2 must still veto an already-expired worker"
    );

    // Subcase 3: upkeep expiry shrinks member.valid_through to 0 (no rebound to u64::MAX), then fresh report recovers.
    let _ = fleet.refresh(r_now);
    let member_vt = fleet.admitted.kept.lock().workers[&key].of[0]
        .since
        .valid_through
        .load(SeqCst);
    assert_eq!(
        member_vt, 0,
        "expired member must hold valid_through == 0 so concurrent readers cannot observe an ABA rebound to u64::MAX"
    );
    fleet.monitor.apply_pushed_load(
        &workers[0],
        0,
        &DatedBrief(0.0, None),
        r_now + Duration::from_millis(20),
    );
    fleet.monitor.flush_pushed_for_test();
    fleet.publish(r_now);
    assert_eq!(
        fleet
            .admitted
            .verdicts(&limits, Some(-100))
            .for_request(0, 0)
            .at(&fleet.admitted, &fleet.clock, r_now)
            .overloaded(Role::Single, key),
        Some(false),
        "fresh report after expiry must reopen the worker"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn standing_vetoes_worker_across_shrink_then_overload_restate_race() {
    use smg_worker::worker::{LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot};

    use crate::engine::{records::WorkerVerdict, view::Role};

    struct DatedBrief(f64, Option<u32>);

    impl LoadRecord for DatedBrief {
        fn age(&self) -> Duration {
            Duration::ZERO
        }
        fn telemetry(&self) -> LoadTelemetry {
            LoadTelemetry::all()
        }
        fn fields(&self) -> SchedulerLoadSnapshot {
            let stated = |name: &str, value, age_ms| NamedValue {
                name: name.into(),
                unit: "tokens".into(),
                value,
                age_ms,
            };
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                num_waiting_reqs: 1,
                values: vec![stated("brief", self.0, self.1), stated("held", 0.0, None)],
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

    let workers = ready("shrink-then-over", 1);
    let fleet = Arc::new(Fleet::of(&workers, [SHORT, LONG], ENFORCE));
    let start = fleet.start;
    let (limits, _list) = fleet.list("shrink-then-over", &workers, start);
    let t1 = start + Duration::from_secs(2);
    fleet.monitor.apply_pushed_load(
        &workers[0],
        0,
        &DatedBrief(10.0, None),
        t1 + Duration::from_millis(20),
    );
    fleet.monitor.flush_pushed_for_test();
    fleet.publish(t1);
    let key = (worker_id(&*workers[0]), 0);

    let r_now = start + Duration::from_millis(3_000);
    let verdicts = fleet
        .admitted
        .verdicts(&limits, Some(-100))
        .for_request(0, 0)
        .at(&fleet.admitted, &fleet.clock, r_now);
    let f1 = Arc::clone(&fleet);
    let w1 = Arc::clone(&workers[0]);
    let t2 = t1 + Duration::from_millis(100);
    at_standing_step(move || {
        f1.monitor.apply_pushed_load(
            &w1,
            0,
            &DatedBrief(0.0, Some(1_500)),
            t2 + Duration::from_millis(20),
        );
        f1.monitor.flush_pushed_for_test();
        f1.publish(t2);
    });
    let f2 = Arc::clone(&fleet);
    let w2 = Arc::clone(&workers[0]);
    let t3 = start + Duration::from_secs(3);
    push_standing_step(move || {
        f2.monitor.apply_pushed_load(
            &w2,
            0,
            &DatedBrief(10.0, None),
            t3 + Duration::from_millis(20),
        );
        f2.monitor.flush_pushed_for_test();
        f2.publish(t3);
    });
    let verdict = verdicts.overloaded(Role::Single, key);
    clear_standing_step();
    assert_eq!(
        verdict,
        Some(true),
        "reader must not pair 4s deadline, 2.6s clear overload word, and 5s overloaded deadline"
    );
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
                    while fleet.admitted.is_due(&fleet.clock, now) {
                        let reopened = std::hint::black_box(fleet.refresh(now));
                        assert!(!reopened);
                    }
                    took.push(began.elapsed());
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
