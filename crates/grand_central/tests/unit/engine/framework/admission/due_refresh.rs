//! A request's refresh restates only the workers whose bound ran out.

use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    io::Write as _,
    ops::Range,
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
}

pub(in crate::engine::framework::admission) fn count_visit() {
    VISITS.with(|count| count.set(count.get() + 1));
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
        self.admitted.swept_as(early, &self.clock, at).1
    }

    fn bound_of(&self, worker: &Arc<dyn Worker>) -> u64 {
        self.admitted.kept.lock().workers[&(worker_id(&**worker), 0)].valid_through
    }

    /// What a refresh at `at` is to visit: nobody, the due workers, or past a quarter of them all.
    fn to_visit(&self, at: Instant) -> (usize, bool) {
        let over = |bound| bound == 0 || bound < self.clock.micros(at);
        let kept = self.admitted.kept.lock();
        let due = kept.expiries.iter().filter(|entry| over(entry.0)).count();
        let held = kept.workers.len();
        let walks = over(self.through()) && due > held / 4;
        let few = if over(self.through()) { due } else { 0 };
        (if walks { held } else { few }, walks)
    }

    /// The slow recount behind any pass, ended or not: the index has each worker where that worker
    /// says and nobody else. That is at its bound or ahead of it, at a bound among the `over`.
    fn assert_index_holds(&self, over: Range<u64>, behind: &str) {
        let kept = self.admitted.kept.lock();
        let said = kept
            .workers
            .iter()
            .map(|(key, held)| (held.indexed_at, *key));
        let said: BTreeSet<_> = said.filter(|entry| entry.0 != u64::MAX).collect();
        assert_eq!(kept.expiries, said, "the index {behind}");
        for (key, held) in &kept.workers {
            let (entry, bound) = (held.indexed_at, held.valid_through);
            assert!(
                entry == bound || (entry < bound && over.contains(&entry)),
                "{key:?} stands at {entry}, its bound is {bound} {behind}"
            );
        }
    }

    /// No later than the first bound, and ahead of it only where the index is.
    fn assert_first_bound_is_published(&self, behind: &str) {
        let kept = self.admitted.kept.lock();
        let bounds = kept.workers.values().map(|held| held.valid_through);
        let entries = kept.expiries.iter().map(|entry| entry.0);
        let [entry, bound] = [entries.min(), bounds.min()].map(|at| at.unwrap_or(u64::MAX));
        let through = self.through();
        assert!(
            entry <= through && through <= bound,
            "{entry} {through} {bound} {behind}"
        );
    }
}

/// What a pass runs into: a worker whose reads panic, and a panic of its own at a later look.
struct Trouble<'a> {
    faulty: Option<&'a AtomicU8>,
    unwinds: Option<usize>,
}

impl Trouble<'_> {
    /// `None` where the pass unwound.
    fn meets<T>(&self, pass: impl FnOnce() -> T) -> Option<T> {
        fn unwind_behind(looks: usize) {
            look::at_the_look(move || match looks.checked_sub(1) {
                Some(looks) => unwind_behind(looks),
                None => resume_unwind(Box::new("a pass that unwinds")),
            });
        }
        if let Some(mask) = self.faulty {
            mask.store(PANIC_ROUTING_STATE, SeqCst);
        }
        if let Some(looks) = self.unwinds {
            unwind_behind(looks);
        }
        let ended = catch_unwind(AssertUnwindSafe(pass)).ok();
        look::at_the_look(|| {});
        if let Some(mask) = self.faulty {
            mask.store(0, SeqCst);
        }
        ended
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
    fleet.assert_index_holds(0..0, "behind the second worker's bound");
    fleet.assert_first_bound_is_published("behind the second worker's bound");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_refresh_walks_the_fleet_where_more_than_a_quarter_is_due() {
    for (due, visited) in [(2, 2), (3, 8)] {
        let workers = ready("many", 8);
        let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
        let start = fleet.start;
        fleet.report(&workers[..due], start);
        fleet.report(&workers[due..7], start + Duration::from_secs(1));
        fleet.report(&workers[7..], start + Duration::from_millis(1));
        let (limits, _list) = fleet.list("many", &workers[..due], start);
        let (other, _other) = fleet.list("other", &workers[due..], start);
        fleet.publish(start);

        let past = start + SHORT + TICK;
        assert_eq!(visits(|| assert!(!fleet.refresh(past))), visited, "{due}");
        assert!(!limits.open() && other.open(), "{due}");
        let over = if due == 3 {
            fleet.clock.micros(past)
        } else {
            0
        };
        fleet.assert_index_holds(0..over, "behind the first refresh");

        fleet.publish(past);
        fleet.assert_index_holds(0..0, "behind a publication");
        let last = past + Duration::from_millis(1);
        assert_eq!(visits(|| assert!(!fleet.refresh(last))), 1, "{due}");
    }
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
    let (mut latest, mut over) = (fleet.start, 0..0);
    let mut met: BTreeMap<String, usize> = BTreeMap::new();
    for step in 0..10_000 {
        let mut millis = |below| Duration::from_millis(u64::try_from(roll(below)).expect("small"));
        latest += millis(700);
        let behind_by = millis(4_000).saturating_sub(Duration::from_secs(3));
        let now = (latest - behind_by).max(fleet.start);
        if step == 9_500 {
            fleet.admitted.hear_no_report();
            over = 0..0;
            fleet.assert_index_holds(over.clone(), "behind the end of the reports");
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
                let (visited, walks) = fleet.to_visit(now);
                let pass = match (visited, walks) {
                    (0, _) => continue,
                    (_, true) => "a walk",
                    (_, false) => "an indexed refresh",
                };
                let mut faults = 0;
                let refresh = || visits(|| faults = fleet.admitted.refresh(&fleet.clock, now).1);
                let seen = trouble.meets(refresh);
                assert!(seen.is_none_or(|seen| seen == visited), "{pass}: {seen:?}");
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
        let at = fleet.clock.micros(now);
        match (pass, faults) {
            ("a walk", _) => over = 0..at.max(over.end),
            (_, None) => {}
            ("a sweep" | "a join", _) => over = 0..0,
            _ => over.start = at.max(over.start),
        }
        let behind = format!("behind {pass}{how}, step {step}");
        fleet.assert_index_holds(over.clone(), &behind);
        if faults.is_some() {
            fleet.assert_first_bound_is_published(&behind);
        }
    }
    for pass in [
        "a walk",
        "an indexed refresh",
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
    for pass in ["a walk", "an indexed refresh"] {
        let faulty = format!("{pass}, with a fault");
        assert!(
            met.get(&faulty).is_some_and(|&n| n > 10),
            "{faulty}: {met:?}"
        );
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_refresh_that_unwinds_leaves_its_worker_to_the_next_one() {
    let workers = ready("unwound", 4);
    let fleet = Fleet::of(&workers, [LONG, SHORT], ENFORCE);
    let start = fleet.start;
    fleet.report([&workers[0]], start);
    fleet.report(&workers[1..], start + Duration::from_secs(1));
    let (due, _due) = fleet.list("due", &workers[..1], start);
    let (other, _other) = fleet.list("other", &workers[1..], start);
    fleet.publish(start);

    let past = start + SHORT + TICK;
    assert!(UNWINDS.meets(|| fleet.refresh(past)).is_none());
    assert!(due.open(), "the pass ended ahead of its latch");
    let latch = other.latch.load(Relaxed);

    let _ = fleet.refresh(past);
    assert!(!due.open(), "the next request closes the room");
    assert_ne!(other.latch.load(Relaxed), latch, "and latches every room");
    fleet.assert_index_holds(0..0, "behind the second refresh");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_sweep_that_unwinds_behind_a_walk_leaves_every_worker_to_the_next_refresh() {
    let workers = ready("swept", 4);
    let fleet = Fleet::of(&workers, [SHORT, LONG], ENFORCE);
    let (start, second) = (fleet.start, Duration::from_secs(1));
    fleet.report([&workers[0]], start);
    fleet.report(&workers[1..], start + second);
    let (_, _list) = fleet.list("swept", &workers[..1], start);
    let (_, _others) = fleet.list("others", &workers[1..], start);
    fleet.publish(start);
    let walk = start + second + SHORT + TICK;
    assert_eq!(visits(|| assert!(!fleet.refresh(walk))), 4);

    // The sweep restates the one worker whose readiness moved, and ends there.
    workers[0].set_status(WorkerStatus::NotReady);
    assert!(UNWINDS.meets(|| fleet.sweep(false, walk)).is_none());
    let second_ends = fleet.clock.micros(start + LONG);
    assert_eq!(fleet.bound_of(&workers[0]), second_ends);

    let past = start + LONG + TICK;
    let _ = fleet.refresh(past);
    let bound = fleet.bound_of(&workers[0]);
    assert_eq!(
        bound,
        u64::MAX,
        "the refresh found it: no signal of it stands"
    );
    fleet.assert_index_holds(
        0..fleet.clock.micros(past),
        "behind the refresh after the sweep",
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_worker_that_leaves_behind_a_walk_is_not_due_at_the_next_refresh() {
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
    assert_eq!(visits(|| assert!(!fleet.refresh(past))), 8);

    drop(leaves);
    let (_, _nobody) = fleet.list("leaves", &[], past);
    let next = visits(|| assert!(!fleet.refresh(past + TICK)));
    assert_eq!(next, 1, "one worker of the five that stay is due");
    fleet.assert_index_holds(0..0, "behind the second refresh");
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
