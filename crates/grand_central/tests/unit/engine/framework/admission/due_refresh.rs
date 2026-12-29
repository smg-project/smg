//! A request's refresh restates only the workers whose bound ran out.

use std::{
    cell::Cell,
    collections::BTreeSet,
    io::Write as _,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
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

    fn publish(&self, at: Instant) {
        self.admitted
            .reported(&self.monitor.load_snapshot(), &self.clock, at);
    }

    fn refresh(&self, at: Instant) -> bool {
        self.admitted.refresh(&self.clock, at).0
    }

    fn through(&self) -> u64 {
        self.admitted.valid_through.load(Relaxed)
    }

    fn held(&self) -> usize {
        self.admitted.kept.lock().workers.len()
    }

    /// The slow recount: each held worker's own bound against the published first and the index,
    /// which may hold an entry early once a refresh has `walked`.
    fn assert_index_holds(&self, walked: bool, behind: &str) {
        let kept = self.admitted.kept.lock();
        let bounds = kept
            .workers
            .iter()
            .map(|(&key, held)| (held.valid_through, key));
        let finite: BTreeSet<_> = bounds.filter(|&(at, _)| at != u64::MAX).collect();
        let first = finite.first().map_or(u64::MAX, |&(at, _)| at);
        assert_eq!(self.through(), first, "the published bound {behind}");
        if walked {
            let in_time = |&(at, key): &_| kept.expiries.iter().any(|e| e.1 == key && e.0 <= at);
            assert!(finite.iter().all(in_time), "a bound is late {behind}");
        } else {
            assert_eq!(kept.expiries, finite, "the index {behind}");
        }
    }
}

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
    fleet.assert_index_holds(false, "behind the second worker's bound");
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
        fleet.assert_index_holds(due == 3, "behind the first refresh");

        fleet.publish(past);
        fleet.assert_index_holds(false, "behind a publication");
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

/// Every pass that writes a bound runs in a random order, two objects to an address.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_index_of_bounds_equals_a_recount_behind_every_pass() {
    const WORKERS: usize = 12;
    let mask = Arc::new(AtomicU8::new(0));
    let first = ready("held", WORKERS);
    let second = ready("held", WORKERS);
    let second: Vec<_> = second
        .into_iter()
        .map(|worker| panicking_reads(worker, Arc::clone(&mask)))
        .collect();
    let fleet = Fleet::of(&first, [SHORT, LONG], ENFORCE);
    let mut seed = 0x9e37_79b9_u64;
    let mut roll = |below: usize| {
        seed = seed
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405);
        usize::try_from(seed >> 40).expect("24 bits") % below
    };
    let mut lists: [Option<Workers>; 3] = [None, None, None];
    let mut now = fleet.start;
    let (mut walked, mut walks, mut sparse) = (false, 0, 0);
    for step in 0..8_000 {
        now += Duration::from_millis(u64::try_from(roll(500)).expect("small"));
        if step == 7_000 {
            fleet.admitted.hear_no_report();
        }
        let pass = match roll(16) {
            0..=4 => {
                fleet.report([&first[roll(WORKERS)], &first[roll(WORKERS)]], now);
                fleet.publish(now);
                "behind a report"
            }
            5 => {
                for worker in &first {
                    fleet.report([worker], now);
                }
                fleet.publish(now);
                "behind a gap in the reports"
            }
            6..=12 => {
                let seen = visits(|| _ = fleet.refresh(now));
                let walk = seen > fleet.held() / 4;
                walked |= walk;
                walks += usize::from(walk);
                sparse += usize::from(seen != 0 && !walk);
                "behind a refresh"
            }
            13 => {
                drop(fleet.admitted.swept_as(roll(2) == 0, &fleet.clock, now));
                walked = false;
                "behind a sweep"
            }
            14 => {
                mask.store(PANIC_ROUTING_STATE, SeqCst);
                if roll(2) == 0 {
                    walked |= visits(|| _ = fleet.refresh(now)) > fleet.held() / 4;
                } else {
                    fleet.publish(now);
                }
                mask.store(0, SeqCst);
                "behind a read that panicked"
            }
            _ => {
                let pool = roll(lists.len());
                lists[pool] = None;
                let some = (0..WORKERS).filter_map(|at| match roll(4) {
                    0 | 1 => None,
                    2 => Some(Arc::clone(&first[at])),
                    _ => Some(Arc::clone(&second[at])),
                });
                let some: Vec<_> = some.collect();
                lists[pool] = Some(fleet.list(&format!("room-{pool}"), &some, now).1);
                "behind a join"
            }
        };
        fleet.assert_index_holds(walked, &format!("{pass}, step {step}"));
    }
    assert!(
        walks > 100 && sparse > 100,
        "{walks} walks, {sparse} by index"
    );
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
    look::at_the_look(|| panic_any("a refresh that unwinds"));
    let unwound = catch_unwind(AssertUnwindSafe(|| fleet.refresh(past)));
    assert!(unwound.is_err());
    assert!(due.open(), "the pass ended ahead of its latch");
    let latch = other.latch.load(Relaxed);

    let _ = fleet.refresh(past);
    assert!(!due.open(), "the next request closes the room");
    assert_ne!(other.latch.load(Relaxed), latch, "and latches every room");
    fleet.assert_index_holds(false, "behind the second refresh");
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
