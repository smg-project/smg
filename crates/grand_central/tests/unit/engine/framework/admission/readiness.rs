//! A worker that may be ready again asks for [`Admitted::swept`] ahead of its second, and so does a
//! list that names a worker without an observer.

use std::{
    cell::Cell,
    future::Future,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    pin::pin,
    rc::Rc,
    sync::{
        atomic::{AtomicU8, AtomicUsize, Ordering::SeqCst},
        Arc,
    },
    task::{Context, Poll, Wake, Waker},
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig},
    identity::{
        basic::{BasicWorker, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
    runtime::StallReason,
    test_support::{
        no_health_check, panicking_reads, ready_worker, without_runtime_state, WorkerMonitor,
        WorkerRegistry, PANIC_URL,
    },
    worker::{LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot, WorkerStatus},
};
use tokio::sync::Notify;

use super::{
    super::{has_room, Recovery},
    load_limit,
    look::at_the_look,
    on_join_runtime_state, Admitted, CostTerm, IncrementalSink, LoadLimitRule, LoadLimits,
    QueuedSample, COUNT_ONLY, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    engine::records::{worker_id, DecisionClock},
    load::signals::SignalColumn,
};

const SECOND: Duration = Duration::from_secs(1);

type List = Arc<[Arc<dyn Worker>]>;
/// Loses the worker on `true` and brings it back on `false`.
type Turn = Box<dyn Fn(bool)>;

struct Bed {
    admitted: Arc<Admitted>,
    limits: Arc<LoadLimits>,
    recovery: Arc<Recovery>,
    wake: Arc<Notify>,
    clock: DecisionClock,
    start: Instant,
}

fn bed(rule: impl FnOnce(&mut Admitted) -> LoadLimitRule) -> Bed {
    let mut admitted = Admitted::new(1);
    let rule = rule(&mut admitted);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let wake = Arc::new(Notify::new());
    let recovery = Arc::new(Recovery::new(Arc::clone(&wake)));
    admitted.share_recovery(&recovery);
    let limits = admitted.load_limits(0, MODEL).expect("the admission is on");
    Bed {
        admitted: Arc::new(admitted),
        limits,
        recovery,
        wake,
        clock: DecisionClock::new(),
        start: Instant::now(),
    }
}

fn sent(_: &mut Admitted) -> LoadLimitRule {
    load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, None)
}

fn queued(_: &mut Admitted) -> LoadLimitRule {
    load_limit(&[(QUEUED, 1.0)], 4.0, None)
}

fn in_flight(_: &mut Admitted) -> LoadLimitRule {
    load_limit(&[(CostTerm::InFlight, 1.0)], 4.0, None)
}

impl Bed {
    fn at(&self, seconds: u32) -> Instant {
        self.start + SECOND * seconds
    }

    fn staffed_as(&self, model: &str, list: &List, loads: Option<&LoadSnapshot>, at: Instant) {
        let limits = self.admitted.load_limits(0, model).expect("the model's");
        let ids: Vec<_> = list.iter().map(|worker| worker_id(&**worker)).collect();
        let list = (list, &*ids, None);
        self.admitted
            .staffed(&limits, 0, list, loads, &self.clock, at);
    }

    fn staffed(&self, list: &List) {
        self.staffed_as(MODEL, list, None, self.start);
    }

    /// Takes what was told first, as the engine does.
    fn swept(&self, seconds: u32) -> u64 {
        self.told();
        self.admitted.swept(&self.clock, self.at(seconds)).1
    }

    fn open(&self, worker: &Arc<dyn Worker>) -> bool {
        let member = self
            .admitted
            .member_of(&self.limits, 0, (worker_id(&**worker), 0));
        member.is_some_and(|member| has_room(member.load.over.load(SeqCst), 0))
    }

    /// Workers whose room the load limit counts, also one that no list names yet.
    fn counted(&self) -> u32 {
        let mut counted = 0;
        self.admitted.uses(|told| counted += told.workers);
        counted
    }

    /// Whether the ticket task was woken and found a recovery, both taken as it takes them.
    fn told(&self) -> bool {
        let mut cx = Context::from_waker(Waker::noop());
        let woken = pin!(self.wake.notified()).poll(&mut cx).is_ready();
        assert_eq!(
            self.recovery.take(),
            woken,
            "the flag and the wake go together"
        );
        woken
    }
}

fn workers<const N: usize>() -> [Arc<dyn Worker>; N] {
    std::array::from_fn(|at| ready_worker(&format!("http://recovery-{at}:8000"), MODEL))
}

fn breaker(timeout: Duration) -> CircuitBreakerConfig {
    CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: timeout,
        window_duration: Duration::from_secs(60),
    }
}

fn breaker_worker() -> Arc<BasicWorker> {
    let worker = <BasicWorkerBuilder>::new("http://recovery-breaker:8000")
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .circuit_breaker_config(breaker(Duration::from_secs(60)))
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

#[test]
fn every_kind_of_recovery_starts_a_sweep_and_no_loss_does() {
    let worker = breaker_worker();
    let list: List = Arc::from([Arc::clone(&worker) as Arc<dyn Worker>]);
    let bed = bed(sent);
    bed.staffed(&list);
    bed.swept(0);

    let status = |status| {
        let worker = Arc::clone(&worker);
        Box::new(move |lost| worker.set_status(if lost { status } else { WorkerStatus::Ready }))
            as Turn
    };
    let (opened, stalled) = (Arc::clone(&worker), Arc::clone(&worker));
    let kinds: [(&str, Turn); 5] = [
        ("not ready", status(WorkerStatus::NotReady)),
        ("draining", status(WorkerStatus::Draining)),
        ("failed", status(WorkerStatus::Failed)),
        (
            "breaker",
            Box::new(move |lost| {
                if lost {
                    opened.record_circuit_breaker_outcome(false);
                } else {
                    opened.reset_circuit_breaker();
                }
            }),
        ),
        (
            "stall",
            Box::new(move |lost| {
                assert!(stalled.set_stall(lost.then_some(StallReason::Unreachable)));
            }),
        ),
    ];
    let mut at = 0;
    for overloaded in [false, true] {
        worker.set_overloaded(overloaded);
        for (kind, turn) in &kinds {
            let case = format!("{kind}, overloaded={overloaded}");
            at += 1;
            turn(true);
            assert!(!bed.told(), "{case}: a loss starts no sweep");
            assert!(bed.open(&list[0]), "{case}: and closes nothing itself");
            bed.swept(at);
            assert!(!bed.open(&list[0]), "{case}: the sweep closes it");
            assert!(!bed.told(), "{case}: and starts no other");
            turn(false);
            assert!(bed.told(), "{case}: the recovery is told");
            assert_eq!(bed.swept(at), 0);
            assert!(bed.open(&list[0]), "{case}: the sweep opens it");
        }
    }
}

#[test]
fn a_list_asks_for_the_sweep_only_if_it_names_a_worker_without_an_observer() {
    let [first, second] = workers();
    let lists: [List; 3] = [
        Arc::from([Arc::clone(&first)]),
        Arc::from([Arc::clone(&first)]),
        Arc::from([first, second]),
    ];
    let bed = bed(sent);
    bed.staffed(&lists[0]);
    assert!(bed.told());
    bed.swept(1);
    bed.staffed(&lists[1]);
    assert!(!bed.told(), "the sweep attached its observer");
    bed.staffed(&lists[2]);
    assert!(bed.told());
}

struct TwoValues;

impl LoadRecord for TwoValues {
    fn age(&self) -> Duration {
        QueuedSample(0).age()
    }
    fn telemetry(&self) -> LoadTelemetry {
        QueuedSample(0).telemetry()
    }
    fn fields(&self) -> SchedulerLoadSnapshot {
        let value = |name: &str| NamedValue {
            name: name.into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        };
        SchedulerLoadSnapshot {
            values: vec![value("long"), value("short")],
            ..QueuedSample(0).fields()
        }
    }
    fn values_sent(&self) -> usize {
        2
    }
    fn engine_silence(&self) -> Option<Duration> {
        QueuedSample(0).engine_silence()
    }
    fn reports_every_step(&self) -> bool {
        QueuedSample(0).reports_every_step()
    }
    fn prefill_pending(&self) -> Option<u64> {
        QueuedSample(0).prefill_pending()
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_early_pass_keeps_the_deadline_that_a_request_moved() {
    let [back, open, other] = workers();
    let registry = Arc::new(WorkerRegistry::new());
    for worker in [&back, &open, &other] {
        assert!(registry.register(Arc::clone(worker)).is_some());
    }
    let sink = Arc::new(IncrementalSink);
    let monitor = Arc::new(WorkerMonitor::with_sink(registry, sink, 60, false, false));
    let report = |worker: &Arc<dyn Worker>, at: Instant| {
        monitor.apply_pushed_load(worker, 0, &TwoValues, at);
        monitor.flush_pushed_for_test();
        monitor.load_snapshot()
    };
    // Two admissions, each on a value of its own: one ages out after 5 seconds, `bed.limits` after 15.
    let bed = bed(|admitted| {
        let ages = [("long", 0, MAX_AGE), ("short", 1, MAX_AGE / 3)];
        let columns = ages.map(|(name, at, age)| {
            SignalColumn::new(name, "tokens", at, u32::try_from(age.as_millis()).ok())
        });
        admitted.name_signals(&columns);
        let [long, short] = columns.map(|column| LoadLimitRule {
            signals: [(column, 1.0)].into_iter().collect(),
            ..queued(admitted)
        });
        admitted.admit("long", (0, i32::MAX), vec![long], COUNT_ONLY, []);
        short
    });
    let list: List = Arc::from([Arc::clone(&back), Arc::clone(&open)]);
    let loads = report(&open, bed.start);
    let short = bed
        .admitted
        .load_limits(1, MODEL)
        .expect("the other admission");
    for limits in [&bed.limits, &short] {
        let ids: Vec<_> = list.iter().map(|worker| worker_id(&**worker)).collect();
        let list = (&list, &*ids, None);
        bed.admitted
            .staffed(limits, 0, list, Some(&loads), &bed.clock, bed.start);
    }
    bed.admitted.reported(&loads, &bed.clock, bed.start);
    back.set_status(WorkerStatus::NotReady);
    bed.swept(1);

    // A request finds the shorter age over, which leaves the longer one as the next deadline.
    bed.admitted.refresh(&bed.clock, bed.at(6));
    back.set_status(WorkerStatus::Ready);
    bed.swept(7);
    let unrelated = report(&other, bed.at(8));
    bed.admitted.reported(&unrelated, &bed.clock, bed.at(8));
    assert!(bed.open(&open));
    bed.admitted.refresh(&bed.clock, bed.at(16));
    assert!(!bed.open(&open), "the longer age is over as well");
}

#[test]
fn an_early_pass_retires_a_recovered_worker_that_no_live_list_names() {
    let [worker] = workers();
    let list: List = Arc::from([Arc::clone(&worker)]);
    let bed = bed(sent);
    bed.staffed(&list);
    worker.set_status(WorkerStatus::NotReady);
    bed.swept(1);
    worker.set_status(WorkerStatus::Ready);
    drop(list);
    bed.swept(1);
    assert!(!bed.open(&worker));
    assert!(bed.admitted.kept.lock().workers.is_empty());
}

#[test]
fn a_join_that_panicked_before_its_list_was_recorded_leaves_no_observer_and_no_room() {
    let [joined, fails] = workers();
    let list: List = Arc::from([Arc::clone(&joined), fails]);
    let bed = bed(in_flight);
    let unwound = {
        let reads = Cell::new(0);
        let _hook = on_join_runtime_state(move |_| {
            reads.set(reads.get() + 1);
            if reads.get() == 2 {
                panic_any("the second worker's load limit reads its runtime");
            }
        });
        catch_unwind(AssertUnwindSafe(|| bed.staffed(&list)))
    };
    assert!(unwound.is_err());
    for _ in 0..2 {
        joined.set_status(WorkerStatus::NotReady);
        joined.set_status(WorkerStatus::Ready);
        assert!(!bed.told());
        bed.swept(1);
        assert_eq!(bed.counted(), 0);
        assert!(bed.admitted.kept.lock().workers.is_empty());
    }
}

#[test]
fn an_early_pass_reads_a_pending_report_before_it_opens_the_worker() {
    let mask = Arc::new(AtomicU8::new(0));
    let [inner] = workers();
    let worker = panicking_reads(inner, Arc::clone(&mask));
    let url = worker.url().to_owned();
    let list: List = Arc::from([Arc::clone(&worker)]);
    let bed = bed(queued);
    let loads = |queued: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.sampled_at = Some(at);
        LoadSnapshot::from_loads_for_test(std::iter::once((url.clone(), report)).collect())
    };
    bed.staffed_as(MODEL, &list, Some(&loads(0, bed.start)), bed.start);
    assert!(bed.open(&worker));
    worker.set_status(WorkerStatus::NotReady);
    bed.swept(1);

    mask.store(PANIC_URL, SeqCst);
    let full = loads(9, bed.at(1));
    assert_eq!(bed.admitted.reported(&full, &bed.clock, bed.at(1)), 1);
    mask.store(0, SeqCst);
    worker.set_status(WorkerStatus::Ready);
    bed.swept(1);
    assert!(
        !bed.open(&worker),
        "the idle report that the full one replaced opens nothing"
    );
}

#[test]
fn a_first_list_reads_a_runtime_only_for_a_limit_on_requests_in_flight() {
    for (rule, own) in [(sent as fn(&mut Admitted) -> _, 0), (in_flight, 1)] {
        let list: List = Arc::from(workers::<3>());
        let bed = bed(rule);
        let reads = Rc::new(Cell::new(0));
        let counts = Rc::clone(&reads);
        let _hook = on_join_runtime_state(move |_| counts.set(counts.get() + 1));
        bed.staffed(&list);
        assert_eq!(reads.take(), 3 * own, "a request attaches no observer");
        bed.swept(1);
        assert_eq!(reads.take(), 3, "the sweep attaches them");
        bed.swept(2);
        assert_eq!(reads.take(), 0);
    }
}

#[test]
fn a_runtime_read_that_panics_is_a_fault_and_is_tried_again_at_the_next_sweep() {
    let [worker] = workers();
    let list: List = Arc::from([Arc::clone(&worker)]);
    let bed = bed(sent);
    bed.staffed(&list);
    {
        let _hook = on_join_runtime_state(|_| panic_any("a runtime read"));
        assert_eq!(bed.swept(1), 1);
        assert_eq!(bed.swept(2), 1);
    }
    assert!(bed.open(&worker), "the pass judges the worker all the same");
    worker.set_status(WorkerStatus::NotReady);
    assert_eq!(bed.swept(3), 0);
    worker.set_status(WorkerStatus::Ready);
    assert!(bed.told());
}

#[test]
fn a_worker_without_a_runtime_is_no_fault_and_waits_for_the_sweep() {
    let [inner] = workers();
    let worker = without_runtime_state(inner);
    let list: List = Arc::from([Arc::clone(&worker)]);
    let bed = bed(sent);
    bed.staffed(&list);
    worker.set_status(WorkerStatus::NotReady);
    assert_eq!(bed.swept(1), 0);
    worker.set_status(WorkerStatus::Ready);
    assert!(!bed.told());
    assert!(!bed.open(&worker));
    assert_eq!(bed.swept(2), 0);
    assert!(bed.open(&worker));
}

#[test]
fn a_recovery_through_a_retired_handle_is_told_at_each_step() {
    let [retired, current] = [(); 2].map(|()| breaker_worker());
    assert!(current.inherit_shared_state_from(retired.as_ref()));
    retired.abort_background_tasks();
    let list: List = Arc::from([current as Arc<dyn Worker>]);
    let bed = bed(sent);
    bed.staffed(&list);
    bed.swept(1);
    retired.set_status(WorkerStatus::NotReady);
    assert!(retired.set_stall(Some(StallReason::Unreachable)));
    bed.told();
    bed.swept(2);
    assert!(!bed.open(&list[0]));

    retired.set_status(WorkerStatus::Ready);
    assert!(bed.told(), "the state is stale, so it may be a recovery");
    bed.swept(2);
    assert!(!bed.open(&list[0]), "it is still stalled");
    // That sweep published the stall in place of the stale mark, which tells once more.
    bed.told();
    assert!(!bed.told());
    assert!(retired.set_stall(None));
    assert!(bed.told(), "the sweep cleared the stale mark");
    bed.swept(2);
    assert!(bed.open(&list[0]));
}

#[test]
fn a_replacement_whose_runtime_read_panics_fails_neither_the_sweep_nor_another_models_first_list() {
    for by_sweep in [true, false] {
        let [old] = workers();
        let [newer] = workers();
        let kept: List = Arc::from([Arc::clone(&old)]);
        let gone: List = Arc::from([Arc::clone(&newer)]);
        let bed = bed(sent);
        bed.staffed(&kept);
        bed.staffed(&gone);
        drop(gone);
        let other: List = Arc::from([ready_worker("http://recovery-other:8000", "other")]);
        {
            let _hook = on_join_runtime_state(|_| panic_any("a runtime read"));
            if by_sweep {
                assert_eq!(bed.swept(1), 1, "the observer's read is a fault of its own");
            } else {
                bed.staffed_as("other", &other, None, bed.at(1));
            }
        }
        let key = (worker_id(&*old), 0);
        let bound = bed.admitted.kept.lock();
        let held = bound.workers.get(&key).expect("the address stands");
        assert!(
            held.holds(&old),
            "by_sweep={by_sweep}: bound to the survivor"
        );
        drop(bound);
        assert!(bed.open(&old), "by_sweep={by_sweep}");
    }
}

#[test]
fn a_rebound_worker_is_watched_in_place_of_the_one_it_replaces() {
    let [old] = workers();
    let [newer] = workers();
    let kept: List = Arc::from([Arc::clone(&old)]);
    let gone: List = Arc::from([Arc::clone(&newer)]);
    let bed = bed(sent);
    bed.staffed(&kept);
    bed.staffed(&gone);
    drop(gone);
    bed.swept(1);
    newer.set_status(WorkerStatus::NotReady);
    newer.set_status(WorkerStatus::Ready);
    assert!(!bed.told(), "the replaced registration is watched no more");
    old.set_status(WorkerStatus::NotReady);
    old.set_status(WorkerStatus::Ready);
    assert!(bed.told());
}

#[test]
fn a_recovery_behind_a_restates_readiness_read_leads_to_another_pass() {
    let [worker] = workers();
    let list: List = Arc::from([Arc::clone(&worker)]);
    let bed = bed(sent);
    bed.staffed(&list);
    worker.set_status(WorkerStatus::NotReady);
    let back = Arc::clone(&worker);
    // Between the sweep's read of the worker and its write of the mark.
    at_the_look(move || back.set_status(WorkerStatus::Ready));
    bed.swept(1);
    assert!(!bed.open(&worker), "the sweep wrote what it had read");
    assert!(bed.told());
    bed.swept(1);
    assert!(bed.open(&worker));
}

#[test]
fn a_loss_and_a_recovery_that_are_told_together_start_a_sweep() {
    let [worker, other] = workers();
    let list: List = Arc::from([Arc::clone(&worker)]);
    let bed = bed(sent);
    bed.staffed(&list);
    bed.swept(1);
    // A publish lock holds back every callback of its thread.
    let runtime = other.runtime_state().expect("a runtime");
    runtime.with_publish_lock(|| {
        worker.set_status(WorkerStatus::NotReady);
        bed.swept(2);
        worker.set_status(WorkerStatus::Ready);
    });
    assert!(!bed.open(&worker));
    assert!(bed.told(), "both callbacks read a worker that is ready");
}

struct SeesTheLock {
    admitted: Arc<Admitted>,
    woken: AtomicUsize,
    locked: AtomicUsize,
}

impl Wake for SeesTheLock {
    fn wake(self: Arc<Self>) {
        self.woken.fetch_add(1, SeqCst);
        self.locked
            .fetch_add(usize::from(self.admitted.is_locked()), SeqCst);
    }
}

#[test]
fn a_wake_that_starts_in_a_pass_waits_until_its_locks_are_free() {
    let worker = breaker_worker();
    let list: List = Arc::from([Arc::clone(&worker) as Arc<dyn Worker>]);
    let bed = bed(sent);
    bed.staffed(&list);
    worker.record_circuit_breaker_outcome(false);
    bed.swept(1);
    assert!(!bed.open(&list[0]));

    // The breaker's timeout is over, and the sweep's own read of the worker publishes that.
    let expired = CircuitBreaker::with_config_and_label(breaker(Duration::ZERO), String::new());
    expired.record_outcome(false);
    worker.circuit_breaker.store(Arc::new(expired));
    let sees = Arc::new(SeesTheLock {
        admitted: Arc::clone(&bed.admitted),
        woken: AtomicUsize::new(0),
        locked: AtomicUsize::new(0),
    });
    let waker = Waker::from(Arc::clone(&sees));
    let mut told = pin!(bed.wake.notified());
    assert_eq!(
        told.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Pending
    );
    bed.swept(2);
    assert_eq!(sees.woken.load(SeqCst), 1);
    assert_eq!(
        sees.locked.load(SeqCst),
        0,
        "a synchronous waker may restate"
    );
    assert!(bed.open(&list[0]), "the same pass opens it");
}
