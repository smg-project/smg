//! A worker that is ready again reopens by the sweep's own pass, run early
//! ([`Admitted::recovered`]); a loss of readiness waits for [`Admitted::swept`].

use std::{
    cell::Cell,
    future::Future,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    pin::pin,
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
    test_support::{no_health_check, panicking_reads, ready_worker, PANIC_URL},
    worker::{NamedValue, WorkerStatus},
};
use tokio::sync::Notify;

use super::{
    super::{has_room, BandTerms, Recovery},
    expiring_queued_rule, load_limit,
    look::at_the_look,
    on_join_runtime_state, Admitted, BandEntries, CostTerm, Hold, LoadLimitRule, LoadLimits,
    COUNT_ONLY, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    document::spec::QueuePreemptible,
    engine::records::{worker_id, DecisionClock},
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
    bed_holding(COUNT_ONLY, rule)
}

fn bed_holding(hold: Hold, rule: impl FnOnce(&mut Admitted) -> LoadLimitRule) -> Bed {
    let mut admitted = Admitted::new(1);
    let rule = rule(&mut admitted);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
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

    fn swept(&self, seconds: u32) -> u64 {
        self.admitted.swept(&self.clock, self.at(seconds)).1
    }

    fn recovered(&self, seconds: u32) -> u64 {
        self.admitted.recovered(&self.clock, self.at(seconds)).1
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
fn every_kind_of_recovery_tells_the_ticket_task_and_no_loss_does() {
    let worker = breaker_worker();
    let list: List = Arc::from([Arc::clone(&worker) as Arc<dyn Worker>]);
    let bed = bed(sent);
    bed.staffed(&list);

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
            assert!(!bed.told(), "{case}: a loss starts no pass");
            assert!(bed.open(&list[0]), "{case}: and closes nothing itself");
            bed.swept(at);
            assert!(!bed.open(&list[0]), "{case}: the sweep closes it");
            assert!(!bed.told(), "{case}: nor does the sweep that closes it");
            turn(false);
            assert!(bed.told(), "{case}: the recovery is told");
            assert_eq!(bed.recovered(at), 0);
            assert!(bed.open(&list[0]), "{case}: the early pass opens it");
        }
    }
}

#[test]
fn an_early_pass_opens_the_recovered_worker_and_leaves_a_lost_one_to_the_sweep() {
    let [back, lost] = workers();
    let list: List = Arc::from([Arc::clone(&back), Arc::clone(&lost)]);
    let bed = bed(sent);
    bed.staffed(&list);
    back.set_status(WorkerStatus::NotReady);
    bed.swept(1);

    lost.set_status(WorkerStatus::NotReady);
    back.set_status(WorkerStatus::Ready);
    assert!(bed.told());
    bed.recovered(1);
    assert!(bed.open(&back));
    assert!(
        bed.open(&lost),
        "one worker's recovery closes no other early"
    );
    bed.swept(2);
    assert!(!bed.open(&lost));
}

#[test]
fn an_early_pass_keeps_an_open_workers_next_expiry() {
    let [back, open] = workers();
    let list: List = Arc::from([Arc::clone(&back), Arc::clone(&open)]);
    let bed = bed(|admitted| expiring_queued_rule(admitted, 4.0));
    // The open worker's value ages out first.
    let reports = [(&back, bed.at(2)), (&open, bed.start)].map(|(worker, at)| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        (worker.url().to_owned(), report)
    });
    let loads = LoadSnapshot::from_loads_for_test(reports.into_iter().collect());
    bed.staffed_as(MODEL, &list, Some(&loads), bed.at(2));
    back.set_status(WorkerStatus::NotReady);
    bed.swept(3);
    back.set_status(WorkerStatus::Ready);
    bed.recovered(3);
    assert!(bed.open(&back));
    assert_eq!(
        bed.admitted.valid_through.load(SeqCst),
        bed.clock.micros(bed.start + MAX_AGE),
        "the next request still checks the open worker's value in time"
    );
}

#[test]
fn an_early_pass_leaves_the_once_a_second_work_to_the_sweep() {
    let terms = |bands| BandTerms {
        bands,
        ..BandTerms::default()
    };
    let entries = BandEntries::of([terms((100, i32::MAX)), terms((-100, -1))]).putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let hold = Hold {
        entries,
        ..COUNT_ONLY
    };
    let [worker] = workers();
    let list: List = Arc::from([worker]);
    let bed = bed_holding(hold, sent);
    bed.staffed(&list);
    let outs = || bed.limits.put_out_list().expect("entries that put out");

    outs().owe();
    bed.limits.mark_unobservable_stale();
    bed.admitted.kept.lock().share_changed = true;
    bed.recovered(1);
    assert!(
        outs().take_owed(),
        "a room owed to an arrival is not forgiven early"
    );
    assert_ne!(bed.limits.unobservable_stale_gen(), 0);
    assert!(bed.admitted.kept.lock().share_changed);

    outs().owe();
    bed.swept(2);
    assert!(!outs().take_owed());
    assert_eq!(bed.limits.unobservable_stale_gen(), 0);
    assert!(!bed.admitted.kept.lock().share_changed);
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
    assert!(bed.told());
    bed.recovered(1);
    assert!(!bed.open(&worker));
    assert!(bed.admitted.kept.lock().workers.is_empty());
}

#[test]
fn an_early_pass_opens_nothing_for_a_join_that_panicked_before_its_list_was_recorded() {
    let [joined, fails] = workers();
    let list: List = Arc::from([Arc::clone(&joined), fails]);
    let bed = bed(|_| load_limit(&[(CostTerm::InFlight, 1.0)], 4.0, None));
    let unwound = {
        // Two reads for each worker: the observer's, then the load limit's own.
        let reads = Cell::new(0);
        let _hook = on_join_runtime_state(move |_| {
            reads.set(reads.get() + 1);
            if reads.get() == 4 {
                panic_any("the second worker's load limit reads its runtime");
            }
        });
        catch_unwind(AssertUnwindSafe(|| bed.staffed(&list)))
    };
    assert!(unwound.is_err());
    joined.set_status(WorkerStatus::NotReady);
    joined.set_status(WorkerStatus::Ready);
    assert!(bed.told(), "the first worker's observer outlives the join");
    bed.recovered(1);
    assert_eq!(bed.counted(), 0);
    assert!(bed.admitted.kept.lock().workers.is_empty());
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
    bed.recovered(1);
    assert!(
        !bed.open(&worker),
        "the idle report that the full one replaced opens nothing"
    );
}

#[test]
fn a_runtime_read_that_panics_leaves_the_worker_to_the_sweep_until_the_next_list() {
    let [worker] = workers();
    let list: List = Arc::from([Arc::clone(&worker)]);
    let bed = bed(sent);
    {
        let _hook = on_join_runtime_state(|_| panic_any("a runtime read"));
        bed.staffed(&list);
    }
    assert!(bed.open(&worker), "the join is as without the read");
    worker.set_status(WorkerStatus::NotReady);
    bed.swept(1);
    worker.set_status(WorkerStatus::Ready);
    assert!(!bed.told());
    assert!(!bed.open(&worker));
    bed.swept(2);
    assert!(bed.open(&worker));

    let again: List = Arc::from([Arc::clone(&worker)]);
    bed.staffed_as(MODEL, &again, None, bed.at(2));
    worker.set_status(WorkerStatus::NotReady);
    bed.swept(3);
    worker.set_status(WorkerStatus::Ready);
    assert!(bed.told(), "the next list attached the observer");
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
                assert_eq!(bed.swept(1), 0);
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
    bed.recovered(1);
    assert!(bed.open(&worker));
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
