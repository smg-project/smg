use std::{
    future::Future,
    panic::panic_any,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        mpsc, Arc, Mutex,
    },
    task::{Context, Poll, Waker},
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    identity::{
        basic::{Worker, WorkerLoadGuard},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
    runtime::StallReason,
    test_support::{count_worker_reads, no_health_check, ready_worker},
    worker::{NamedValue, WorkerLoadResponse, WorkerStatus},
};
use tokio::sync::Notify;

use super::{
    at_the_panicked_sample, load_limit, load_panics::on_worker_load, room_holding, Admitted,
    BandEntries, CostTerm, DispatchCredit, Hold, LoadLimitRule, OwnLimit, Part, Room, SentSettings,
    WorkerId, COUNT_ONLY, MODEL, QUEUED,
};
use crate::{
    document::spec::QueueOrder,
    engine::{
        decision::Target,
        framework::admission::{at_the_in_flight_read, over_bit, BandTerms, RequestTerms, FIRST},
        records::{worker_id, DecisionClock, WorkerVerdict},
        view::Role,
    },
    load::signals::SignalColumn,
    tracking::lease::{Lease, Side},
};

fn enforced_hold() -> Hold {
    Hold {
        enforce: true,
        queue_size: 8,
        queue_timeout_ms: 60_000,
        ..COUNT_ONLY
    }
}

fn enforced_room(limit: f64, workers: usize) -> (Room, Arc<DispatchCredit>, Instant) {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            limit,
            Some(&tally),
        )
    };
    let room = room_holding(enforced_hold(), |_| vec![rule], workers);
    let start = Instant::now();
    let reports: Vec<_> = (0..workers).map(|at| (at, 0)).collect();
    room.staffed(&room.loads(&reports, start), start);
    (room, tally, start)
}

fn breaker_worker(url: &str) -> Arc<dyn Worker> {
    let cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(60),
        window_duration: Duration::from_secs(60),
    };
    let worker = <BasicWorkerBuilder>::new(url)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .circuit_breaker_config(cb)
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

#[test]
fn draining_idle_worker_immediately_closes_room_and_ready_reopens() {
    let (room, tally, start) = enforced_room(1.0, 2);
    room.send(&tally, 0, 1, start);
    assert!(room.load_limits.open(), "idle worker 1 still holds room");

    room.workers[1].set_status(WorkerStatus::Draining);
    assert!(
        !room.load_limits.open(),
        "draining sole idle worker must close LoadLimits immediately without a sweep"
    );

    room.workers[1].set_status(WorkerStatus::Ready);
    assert!(
        room.load_limits.open(),
        "returning worker to Ready must reopen LoadLimits immediately without a sweep"
    );
}

#[test]
fn not_ready_and_failed_transitions_immediately_close_and_ready_reopens() {
    let (room, tally, start) = enforced_room(1.0, 2);
    room.send(&tally, 0, 1, start);
    assert!(room.load_limits.open());

    room.workers[1].set_status(WorkerStatus::NotReady);
    assert!(!room.load_limits.open(), "NotReady closes immediately");

    room.workers[1].set_status(WorkerStatus::Failed);
    assert!(!room.load_limits.open(), "Failed stays closed");

    room.workers[1].set_status(WorkerStatus::Ready);
    assert!(room.load_limits.open(), "Ready reopens immediately");
}

#[test]
fn draining_busy_worker_does_not_open_room_when_inflight_completes() {
    let mut admitted = Admitted::new(1);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        ready_worker("http://busy-0:8000", MODEL),
        ready_worker("http://busy-1:8000", MODEL),
    ]);
    let ids: Vec<WorkerId> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&load_limits, 0, (&workers, &ids, None), None, &clock, start);

    workers[0].increment_load();
    workers[1].increment_load();
    assert!(!load_limits.open(), "both workers saturated");

    workers[1].set_status(WorkerStatus::Draining);
    workers[1].decrement_load();
    assert!(
        !load_limits.open(),
        "completing in-flight work on a draining worker must not reopen PoolRoom::free"
    );

    workers[1].set_status(WorkerStatus::Ready);
    assert!(
        load_limits.open(),
        "returning drained idle worker to Ready reopens room immediately"
    );

    workers[0].decrement_load();
}

#[test]
fn circuit_breaker_open_and_reset_immediately_toggle_room() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        breaker_worker("http://cb-0:8000"),
        breaker_worker("http://cb-1:8000"),
    ]);
    let ids: Vec<WorkerId> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&load_limits, 0, (&workers, &ids, None), None, &clock, start);

    admitted.sent(ids[0], 0, Part::default());
    assert!(load_limits.open());

    workers[1].record_circuit_breaker_outcome(false);
    assert!(
        !load_limits.open(),
        "opening breaker on sole idle worker closes LoadLimits immediately"
    );

    workers[1].reset_circuit_breaker();
    assert!(
        load_limits.open(),
        "resetting breaker reopens LoadLimits immediately"
    );
}

#[test]
fn stall_set_and_clear_immediately_toggle_room() {
    let (room, tally, start) = enforced_room(1.0, 2);
    room.send(&tally, 0, 1, start);
    assert!(room.load_limits.open());

    assert!(room.workers[1].set_stall(Some(StallReason::Unreachable)));
    assert!(
        !room.load_limits.open(),
        "stalling sole idle worker closes LoadLimits immediately"
    );

    assert!(room.workers[1].set_stall(None));
    assert!(
        room.load_limits.open(),
        "clearing stall reopens LoadLimits immediately"
    );
}

#[test]
fn readiness_transitions_update_usage_and_worker_count_without_sweep() {
    let (room, _, _) = enforced_room(2.0, 2);
    assert_eq!(room.first(), (0.0, 4.0, 2));

    room.workers[1].set_status(WorkerStatus::Draining);
    assert_eq!(
        room.first(),
        (0.0, 2.0, 1),
        "draining worker must drop from both ceiling and worker count immediately"
    );

    room.workers[1].set_status(WorkerStatus::Ready);
    assert_eq!(
        room.first(),
        (0.0, 4.0, 2),
        "recovered worker must restore ceiling and worker count immediately"
    );
}

#[test]
fn worker_replacement_and_departure_drop_old_readiness_observers() {
    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();

    let w0 = ready_worker("http://rep-0:8000", MODEL);
    let w1_old = ready_worker("http://rep-1:8000", MODEL);
    let ids = [worker_id(&*w0), worker_id(&*w1_old)];
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1_old)]);
    admitted.staffed(&load_limits, 0, (&list1, &ids, None), None, &clock, start);
    let lease = Lease {
        issued_micros: clock.micros(start),
        ..Default::default()
    };
    let target = Target {
        id: ids[0],
        ..Default::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    admitted.sent(ids[0], 0, Part::default());
    assert!(load_limits.open());

    let w1_new = ready_worker("http://rep-1:8000", MODEL);
    let list2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1_new)]);
    drop(list1);
    admitted.staffed(&load_limits, 0, (&list2, &ids, None), None, &clock, start);

    w1_old.set_status(WorkerStatus::Draining);
    assert!(
        load_limits.open(),
        "draining replaced worker handle must not close replacement's room"
    );

    w1_new.set_status(WorkerStatus::Draining);
    assert!(
        !load_limits.open(),
        "draining active replacement closes room immediately"
    );

    drop(list2);
    admitted.swept(&clock, start + Duration::from_secs(1));
    w1_new.set_status(WorkerStatus::Ready);
    assert!(
        !load_limits.open(),
        "departed worker returning to Ready must not reopen retired room"
    );
}

#[test]
fn sized_pool_drain_closes_and_ready_reopens_and_wakes_waiters() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally))
    };
    let entries = BandEntries::of([BandTerms {
        bands: (i32::MIN, -1),
        queue_timeout_ms: 60_000,
        queue_size: 8,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::NOTHING
    }]);
    let hold = Hold {
        enforce: true,
        queue_size: 8,
        queue_timeout_ms: 60_000,
        entries,
        ..COUNT_ONLY
    };
    let room = room_holding(hold, |_| vec![rule], 2);
    let notify = Arc::new(Notify::new());
    room.admitted.share_readiness_wake(Arc::clone(&notify));
    let mut cx = Context::from_waker(Waker::noop());
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    room.send(&tally, 0, 8, start);
    let large = Part {
        tokens: 8,
        uncached: 0,
        output: 0,
    };
    assert!(room.load_limits.fits(large, FIRST));

    room.workers[1].set_status(WorkerStatus::Draining);
    assert!(
        !room.load_limits.fits(large, FIRST),
        "draining worker 1 removes the sole 8-token fit immediately"
    );
    room.load_limits.waits(true);
    let mut wake = pin!(notify.notified());
    assert_eq!(wake.as_mut().poll(&mut cx), Poll::Pending);

    room.workers[1].set_status(WorkerStatus::Ready);
    assert!(room.load_limits.fits(large, FIRST));
    assert_eq!(
        wake.as_mut().poll(&mut cx),
        Poll::Ready(()),
        "returning worker 1 to Ready must signal coalesced readiness wake for sized-pool waiters"
    );
    assert!(room.admitted.takes_readiness_owed());
    assert!(!room.admitted.takes_owed());
}

#[test]
fn breaker_timeout_republish_during_restate_defers_wake_until_kept_unlocks() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let admitted = Arc::new(admitted);
    let notify = Arc::new(Notify::new());
    admitted.share_readiness_wake(Arc::clone(&notify));

    let short_cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_millis(15),
        window_duration: Duration::from_secs(60),
    };
    let w1 = <BasicWorkerBuilder>::new("http://stale-1:8000")
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .circuit_breaker_config(short_cb)
        .build();
    w1.set_status(WorkerStatus::Ready);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        ready_worker("http://stale-0:8000", MODEL),
        Arc::new(w1) as Arc<dyn Worker>,
    ]);
    let ids: Vec<WorkerId> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&load_limits, 0, (&workers, &ids, None), None, &clock, start);
    let lease = Lease {
        issued_micros: clock.micros(start),
        ..Default::default()
    };
    let target = Target {
        id: ids[0],
        ..Default::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    admitted.sent(ids[0], 0, Part::default());

    workers[1].record_circuit_breaker_outcome(false);
    assert!(!load_limits.open());
    load_limits.waits(true);

    let mut cx = Context::from_waker(Waker::noop());
    let mut wake = pin!(notify.notified());
    assert_eq!(wake.as_mut().poll(&mut cx), Poll::Pending);

    thread::sleep(Duration::from_millis(30));
    admitted.swept(&clock, start + Duration::from_secs(1));
    assert_eq!(
        wake.as_mut().poll(&mut cx),
        Poll::Ready(()),
        "breaker timeout republish inside restate must not deadlock and must signal readiness wake"
    );
    load_limits.waits(false);
    assert!(load_limits.open());
}

#[test]
fn mid_restate_drain_and_aba_recovery_preserve_live_readiness() {
    let (room, tally, start) = enforced_room(2.0, 2);
    room.send(&tally, 0, 1, start);
    room.send(&tally, 0, 1, start);
    assert!(room.load_limits.open());

    let w1 = Arc::clone(&room.workers[1]);
    let ran = Arc::new(AtomicBool::new(false));
    let ran_cb = Arc::clone(&ran);
    super::look::at_the_look(move || {
        w1.set_status(WorkerStatus::Draining);
        ran_cb.store(true, SeqCst);
    });
    let t1 = start + Duration::from_millis(10);
    room.admitted
        .reported(&room.loads(&[(1, 1)], t1), &room.clock, t1);
    assert!(ran.swap(false, SeqCst), "first look hook must run");
    assert!(
        !room.load_limits.open(),
        "drain racing mid-restate must not be overwritten by restate's earlier Ready read"
    );

    let w1 = Arc::clone(&room.workers[1]);
    let ran_cb = Arc::clone(&ran);
    super::look::at_the_look(move || {
        w1.set_status(WorkerStatus::Ready);
        w1.set_status(WorkerStatus::Draining);
        w1.set_status(WorkerStatus::Ready);
        ran_cb.store(true, SeqCst);
    });
    let t2 = start + Duration::from_millis(20);
    room.admitted
        .reported(&room.loads(&[(1, 0)], t2), &room.clock, t2);
    assert!(ran.load(SeqCst), "second look hook must run");
    assert!(
        room.load_limits.open(),
        "ABA recovery racing mid-restate must not be overwritten by restate's earlier Draining read"
    );
}

#[test]
fn verdict_excludes_not_ready_without_marking_worker_overloaded() {
    let (room, _, _) = enforced_room(2.0, 2);
    room.workers[1].set_status(WorkerStatus::Draining);
    assert!(
        !room.overloaded(1),
        "draining worker is excluded by healthy filter, not overload verdict"
    );
    assert_eq!(room.first(), (0.0, 2.0, 1));
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, Some(-100))
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false)
    );
}

#[test]
fn unready_rejudge_recrosses_racing_increments_before_ready_recovery() {
    let mut admitted = Admitted::new(1);
    let rule = LoadLimitRule {
        reopen: 50,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 3.0, None)
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let worker = ready_worker("http://unready-recross:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&load_limits, 0, (&workers, &ids, None), None, &clock, start);

    for _ in 0..3 {
        worker.increment_load();
    }
    assert!(!load_limits.open(), "worker saturated at 3/3");

    worker.set_status(WorkerStatus::Draining);
    worker.decrement_load();

    let racer = Arc::clone(&worker);
    super::at_the_rejudge(move || {
        racer.increment_load();
        racer.increment_load();
    });
    worker.decrement_load();

    worker.decrement_load();
    worker.set_status(WorkerStatus::Ready);
    assert!(
        !load_limits.open(),
        "racing increments to 3/3 during unready clear must restore overload mark so 2/3 does not reopen above 50% hysteresis"
    );

    worker.decrement_load();
    assert!(
        load_limits.open(),
        "dropping to 1/3 (<= 50% reopen) must reopen room"
    );
}

#[test]
fn formatting_live_admitted_with_expired_breaker_does_not_deadlock_or_republish() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let admitted = Arc::new(admitted);
    let admitted_cb = Arc::clone(&admitted);
    admitted.share_in_flight_wake(
        11,
        Arc::new(move || {
            admitted_cb.uses(|_| {});
        }),
    );
    let notify = Arc::new(Notify::new());
    admitted.share_readiness_wake(Arc::clone(&notify));

    let short_cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_millis(15),
        window_duration: Duration::from_secs(60),
    };
    let w1 = <BasicWorkerBuilder>::new("http://fmt-1:8000")
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .circuit_breaker_config(short_cb)
        .build();
    w1.set_status(WorkerStatus::Ready);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        ready_worker("http://fmt-0:8000", MODEL),
        Arc::new(w1) as Arc<dyn Worker>,
    ]);
    let ids: Vec<WorkerId> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&load_limits, 0, (&workers, &ids, None), None, &clock, start);
    let lease = Lease {
        issued_micros: clock.micros(start),
        ..Default::default()
    };
    let target = Target {
        id: ids[0],
        ..Default::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    admitted.sent(ids[0], 0, Part::default());

    workers[1].record_circuit_breaker_outcome(false);
    assert!(!load_limits.open());
    load_limits.waits(true);

    thread::sleep(Duration::from_millis(30));
    let (tx, rx) = mpsc::channel();
    let to_fmt = Arc::clone(&admitted);
    thread::spawn(move || {
        let _ = tx.send(format!("{to_fmt:?}"));
    });
    let formatted = rx
        .recv_timeout(Duration::from_secs(1))
        .expect("formatting live Admitted with expired open breaker must not deadlock");
    assert!(
        formatted.contains("KeptMutex"),
        "KeptMutex Debug must be opaque"
    );
    assert!(
        !load_limits.open(),
        "formatting Admitted must not traverse workers or republish expired breakers"
    );
    let mut cx = Context::from_waker(Waker::noop());
    let mut wake = pin!(notify.notified());
    assert_eq!(wake.as_mut().poll(&mut cx), Poll::Pending);
    load_limits.waits(false);
}

#[test]
fn request_path_refresh_does_not_scan_unrelated_workers_after_aged_signal_recovery() {
    let col = SignalColumn::new("held", "tokens", 0, Some(500));
    let mut admitted = Admitted::new(2);
    admitted.name_signals(std::slice::from_ref(&col));
    let aged_rule = LoadLimitRule {
        reopen: 100,
        signals: vec![(col, 1.0)].into_boxed_slice(),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 100.0, None)
    };
    let plain_rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, None)
    };
    admitted.admit(
        "aged",
        (i32::MIN, -1),
        vec![aged_rule],
        enforced_hold(),
        [0],
    );
    admitted.admit(
        "plain",
        (i32::MIN, -1),
        vec![plain_rule],
        enforced_hold(),
        [1],
    );
    let notify = Arc::new(Notify::new());
    admitted.share_readiness_wake(Arc::clone(&notify));
    let aged_limits = admitted.load_limits(0, MODEL).expect("aged admission");
    let plain_limits = admitted
        .load_limits(1, "other-model")
        .expect("unrelated admission");

    let w0 = ready_worker("http://aged-0:8000", MODEL);
    let w1 = ready_worker("http://aged-1:8000", MODEL);
    let aged_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let aged_ids: Vec<WorkerId> = aged_workers.iter().map(|w| worker_id(&**w)).collect();

    let unrelated_reads = Arc::new(AtomicUsize::new(0));
    let unrelated = count_worker_reads(
        ready_worker("http://unrelated-0:8000", "other-model"),
        Arc::clone(&unrelated_reads),
    );
    let plain_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&unrelated)]);
    let plain_ids = [worker_id(&*unrelated)];

    let clock = DecisionClock::new();
    let start = Instant::now();
    let report_of = |at: Instant, w0_held: f64, w1_held: f64| {
        let mk = |val: f64| {
            let mut r = WorkerLoadResponse {
                sampled_at: Some(at),
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            r.loads[0].values = vec![NamedValue {
                name: "held".into(),
                unit: "tokens".into(),
                value: val,
                age_ms: None,
            }];
            r
        };
        LoadSnapshot::from_loads_for_test(vec![
            (w0.url().to_owned(), mk(w0_held)),
            (w1.url().to_owned(), mk(w1_held)),
        ])
    };

    let initial = report_of(start, 100.0, 0.0);
    admitted.staffed(
        &aged_limits,
        0,
        (&aged_workers, &aged_ids, None),
        Some(&initial),
        &clock,
        start,
    );
    admitted.staffed(
        &plain_limits,
        0,
        (&plain_workers, &plain_ids, None),
        None,
        &clock,
        start,
    );
    assert!(aged_limits.open(), "w1 has fresh signal room");

    assert!(w1.set_stall(Some(StallReason::Unreachable)));
    assert!(!aged_limits.open(), "stalling w1 closes aged pool");

    unrelated_reads.store(0, SeqCst);
    let fresh_at = start + Duration::from_millis(100);
    assert!(w1.set_stall(None));
    assert!(
        !aged_limits.open(),
        "NOT_READY stays set until upkeep reconciles aged signal"
    );

    assert_eq!(
        admitted.refresh(&clock, fresh_at),
        (false, 0),
        "request-path Admitted::refresh must remain strictly due-only after aged-signal recovery"
    );
    assert!(
        !aged_limits.open(),
        "request-path refresh must not clear deferred NOT_READY before upkeep runs"
    );
    assert_eq!(
        unrelated_reads.load(SeqCst),
        0,
        "request-path Admitted::refresh must perform zero routing_state scans on unrelated workers"
    );

    aged_limits.waits(true);
    assert_eq!(
        admitted.restated_readiness(clock.micros(fresh_at)),
        (true, 0),
        "upkeep readiness wake must reconcile recovered aged-signal worker and reopen waiters"
    );
    aged_limits.waits(false);
    assert!(aged_limits.open(), "fresh aged signal reopens w1 on upkeep");
    assert_eq!(
        unrelated_reads.load(SeqCst),
        0,
        "queued upkeep readiness reconciliation must not scan unrelated workers"
    );

    assert!(w1.set_stall(Some(StallReason::Unreachable)));
    assert!(!aged_limits.open());
    let expired_at = start + Duration::from_millis(600);
    assert!(w1.set_stall(None));
    assert_eq!(
        admitted.refresh(&clock, expired_at),
        (false, 0),
        "due refresh after expiry must keep expired w1 closed"
    );
    assert!(
        !aged_limits.open(),
        "expired aged signal must stay closed after due refresh"
    );
    assert_eq!(
        unrelated_reads.load(SeqCst),
        0,
        "due Admitted::refresh must still perform zero routing_state scans on unrelated workers"
    );
    aged_limits.waits(true);
    assert_eq!(
        admitted.restated_readiness(clock.micros(expired_at)),
        (false, 0)
    );
    aged_limits.waits(false);
    assert!(!aged_limits.open());
    assert_eq!(unrelated_reads.load(SeqCst), 0);
}

#[test]
fn reentrant_breaker_recovery_in_worker_load_during_rejudged_does_not_deadlock() {
    let short_cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_millis(15),
        window_duration: Duration::from_secs(60),
    };
    let w0 = <BasicWorkerBuilder>::new("http://reentrant-room-0:8000")
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .circuit_breaker_config(short_cb)
        .build();
    w0.set_status(WorkerStatus::Ready);
    let worker: Arc<dyn Worker> = Arc::new(w0);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
    rule.request_terms = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &[id], None),
        None,
        &clock,
        start,
    );
    assert!(load_limits.open());

    let guard = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(950, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "load 1 publishes room 900 before decrement"
    );

    worker.record_circuit_breaker_outcome(false);
    assert!(!load_limits.open());
    thread::sleep(Duration::from_millis(30));
    load_limits.waits(true);
    let _ = admitted.takes_owed();
    let _ = admitted.takes_readiness_owed();

    let (done_tx, done_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let _hook = on_worker_load(|w| {
            let _ = w.routing_state();
        });
        drop(guard);
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("load decrement triggering breaker recovery inside Worker::load() must not deadlock on room_lock");
    handle
        .join()
        .expect("load decrement thread must exit cleanly");
    load_limits.waits(false);
    assert!(
        load_limits.open(),
        "breaker recovery during load decrement must reopen LoadLimits"
    );
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(950, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "published request room must reflect decremented load 0"
    );
    assert!(
        admitted.takes_readiness_owed(),
        "readiness recovery during load decrement must owe a readiness wake"
    );

    worker.record_circuit_breaker_outcome(false);
    assert!(!load_limits.open());
    thread::sleep(Duration::from_millis(30));
    load_limits.waits(true);
    let _ = admitted.takes_owed();
    let _ = admitted.takes_readiness_owed();

    let worker_inc = Arc::clone(&worker);
    let (done2_tx, done2_rx) = mpsc::channel();
    let handle2 = thread::spawn(move || {
        let calls = AtomicUsize::new(0);
        let _hook = on_worker_load(move |w| {
            if calls.fetch_add(1, SeqCst) == 1 {
                let _ = w.routing_state();
            }
        });
        let guard = WorkerLoadGuard::with_key(worker_inc, None);
        let _ = done2_tx.send(guard);
    });
    let guard2 = done2_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("load increment triggering breaker recovery inside publish_request_room must not deadlock on room_lock");
    handle2
        .join()
        .expect("load increment thread must exit cleanly");
    load_limits.waits(false);
    assert!(load_limits.open());
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(950, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "published request room must reflect incremented load 1"
    );
    assert!(admitted.takes_readiness_owed());
    drop(guard2);
}

#[test]
fn readiness_recovery_room_publish_load_panic_blocks_fifo_booking() {
    let worker = ready_worker("http://panic-room-0:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
    rule.request_terms = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let notify = Arc::new(Notify::new());
    admitted.share_readiness_wake(Arc::clone(&notify));
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &[id], None),
        None,
        &clock,
        start,
    );
    assert!(load_limits.open());

    worker.set_status(WorkerStatus::NotReady);
    assert!(!load_limits.open());
    load_limits.waits(true);
    let _ = admitted.takes_owed();
    let _ = admitted.takes_readiness_owed();
    let mut cx = Context::from_waker(Waker::noop());
    let mut wake = pin!(notify.notified());
    assert_eq!(wake.as_mut().poll(&mut cx), Poll::Pending);

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let hook = on_worker_load(move |_| {
        if reads_cb.fetch_add(1, SeqCst) == 1 {
            panic_any("room publication load panic during readiness recovery");
        }
    });
    worker.set_status(WorkerStatus::Ready);
    drop(hook);

    assert_eq!(
        reads.load(SeqCst),
        2,
        "threshold read must succeed before room-publication read panics"
    );
    let member = admitted
        .member_of(&load_limits, 0, (id, 0))
        .expect("member");
    assert!(
        member.load.load_panicked.load(SeqCst),
        "room-publication panic must latch load_panicked"
    );
    assert!(
        !load_limits.book(Part::default(), FIRST),
        "FIFO booking must not grant a turn after room-publication load panic"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "standing overload mark must be set after room-publication load panic"
    );
    assert!(
        !admitted.takes_owed() && !admitted.takes_readiness_owed(),
        "panicked readiness recovery must not owe a waiter wake"
    );
    assert_eq!(
        wake.as_mut().poll(&mut cx),
        Poll::Pending,
        "panicked readiness recovery must not notify readiness wake"
    );
    load_limits.waits(false);
    assert!(
        !load_limits.open(),
        "LoadLimits must remain closed after room-publication load panic"
    );
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "standing verdict must mark worker overloaded after room-publication load panic"
    );
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(1, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "request verdict must mark worker overloaded after room-publication load panic"
    );

    admitted.swept(&clock, start + Duration::from_secs(1));
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(
        load_limits.open(),
        "subsequent restate after load panic clears must reopen LoadLimits"
    );
    assert!(
        load_limits.book(Part::default(), FIRST),
        "FIFO booking succeeds after restate clears load_panicked"
    );
    load_limits.unbook(FIRST);
}

#[test]
fn rejudged_panicked_before_sampled_after_even_turn_catches_fresh_panic_after_sweep() {
    let run_case = |with_request_terms: bool| {
        let url = if with_request_terms {
            "http://panic-gap-room:8000"
        } else {
            "http://panic-gap-plain:8000"
        };
        let worker = ready_worker(url, MODEL);
        let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let id = worker_id(&*worker);
        let mut finite = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
        if with_request_terms {
            finite.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
        }
        let unbound = LoadLimitRule {
            index: 1,
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
        };
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "batch",
            (i32::MIN, -1),
            vec![finite, unbound],
            enforced_hold(),
            [0],
        );
        let admitted = Arc::new(admitted);
        let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
        let clock = Arc::new(DecisionClock::new());
        let start = Instant::now();
        admitted.staffed(
            &load_limits,
            0,
            (&workers, &[id], None),
            None,
            &clock,
            start,
        );
        assert!(load_limits.open());
        let member = admitted
            .member_of(&load_limits, 0, (id, 0))
            .expect("member");

        let phase = Arc::new(AtomicUsize::new(0));
        let phase_load = Arc::clone(&phase);
        let hook = on_worker_load(move |_| match phase_load.load(SeqCst) {
            0 => {
                phase_load.store(1, SeqCst);
                panic_any("initial load panic");
            }
            2 => {
                phase_load.store(3, SeqCst);
            }
            3 => {
                phase_load.store(4, SeqCst);
                panic_any("fresh running-window panic after sweep cleared latch");
            }
            _ => {}
        });

        if !with_request_terms {
            let _ = member.load.in_flight();
            assert!(member.load.load_panicked.load(SeqCst));
            assert_eq!(member.load.over.load(SeqCst), 0);
        }

        let admitted_cb = Arc::clone(&admitted);
        let clock_cb = Arc::clone(&clock);
        let member_cb = Arc::clone(&member);
        let phase_cb = Arc::clone(&phase);
        at_the_panicked_sample(move || {
            let _ = admitted_cb.swept(&clock_cb, start + Duration::from_secs(1));
            assert!(
                !member_cb.load.load_panicked.load(SeqCst),
                "sweep must clear load_panicked before rule reads"
            );
            phase_cb.store(2, SeqCst);
        });

        if with_request_terms {
            let _ = member.publish_request_room();
        } else {
            let _ = member.rejudged();
        }
        drop(hook);

        assert_eq!(
            phase.load(SeqCst),
            4,
            "finite rule must succeed and unbound rule panic after sweep cleared latch"
        );
        assert!(
            member.load.load_panicked.load(SeqCst),
            "fresh running-window panic must latch load_panicked"
        );
        assert_ne!(
            member.load.over.load(SeqCst) & over_bit(0, 0),
            0,
            "finite candidate.in_flight rule must be marked overloaded after fresh panic"
        );
        assert!(
            !load_limits.open(),
            "LoadLimits must close after fresh panic following sweep clear"
        );
        assert!(
            !load_limits.book(Part::default(), FIRST),
            "FIFO booking must not grant a turn after fresh panic following sweep clear"
        );

        let _ = admitted.swept(&clock, start + Duration::from_secs(2));
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(load_limits.open());
    };

    run_case(true);
    run_case(false);
}

#[test]
fn rejudged_room_only_retry_preserves_observed_reopen_below_ceiling() {
    let worker = ready_worker("http://reopen-retry-0:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let mut rule = LoadLimitRule {
        reopen: 50,
        ..load_limit(&[(CostTerm::InFlight, 100.0)], 300.0, None)
    };
    rule.request_terms = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &[id], None),
        None,
        &clock,
        start,
    );
    assert!(load_limits.open());
    let member = admitted
        .member_of(&load_limits, 0, (id, 0))
        .expect("member");

    let g1 = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    let g2 = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    let g3 = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    assert!(!load_limits.open());
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);

    drop(g3);
    assert!(
        !load_limits.open(),
        "load 2 stays above 50% reopen mark 1.5"
    );

    let raced = Arc::new(Mutex::new(None));
    let raced_cb = Arc::clone(&raced);
    let worker_cb = Arc::clone(&worker);
    at_the_in_flight_read(move || {
        *raced_cb.lock().expect("raced slot") = Some(WorkerLoadGuard::with_key(worker_cb, None));
    });
    drop(g2);

    assert!(
        raced.lock().expect("raced slot").is_some(),
        "in-flight read hook must race an increment from 1 to 2"
    );
    assert!(
        load_limits.open(),
        "room-only retry must preserve observed reopen while live load stays below ceiling"
    );
    assert_eq!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "standing overload mark must clear when live load 2 stays below ceiling 3"
    );
    assert!(
        load_limits.book(Part::default(), FIRST),
        "FIFO booking must succeed after room-only retry below ceiling"
    );
    load_limits.unbook(FIRST);
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(150, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "published request room must reflect raced load 2 (100-token room)"
    );
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(50, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "50-token prompt fits remaining 100-token room at load 2"
    );

    *raced.lock().expect("raced slot") = None;
    drop(g1);
    assert!(load_limits.open());

    let g1 = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    let g2 = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    let g3 = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    assert!(!load_limits.open());
    drop(g3);
    assert!(!load_limits.open());

    let raced_pair = Arc::new(Mutex::new(Vec::new()));
    let raced_pair_cb = Arc::clone(&raced_pair);
    let worker_cb = Arc::clone(&worker);
    at_the_in_flight_read(move || {
        let mut guards = raced_pair_cb.lock().expect("raced pair");
        guards.push(WorkerLoadGuard::with_key(Arc::clone(&worker_cb), None));
        guards.push(WorkerLoadGuard::with_key(worker_cb, None));
    });
    drop(g2);

    assert_eq!(raced_pair.lock().expect("raced pair").len(), 2);
    assert!(
        !load_limits.open(),
        "room-only retry must not reopen when live load re-reached ceiling"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "standing overload mark must remain set at ceiling"
    );
    assert!(
        !load_limits.book(Part::default(), FIRST),
        "FIFO booking must remain blocked when live load re-reached ceiling"
    );

    raced_pair.lock().expect("raced pair").clear();
    drop(g1);
    assert!(load_limits.open());
}

#[test]
fn publish_request_room_seq_check_prevents_stale_room_overwrite() {
    let worker = ready_worker("http://room-seq-publish:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
    rule.request_terms = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &[id], None),
        None,
        &clock,
        start,
    );
    let since = admitted
        .member_of(&load_limits, 0, (id, 0))
        .expect("member");
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(950, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "load 0 initially publishes 1000-token room"
    );

    let held = Arc::new(Mutex::new(None));
    let held_cb = Arc::clone(&held);
    let worker_cb = Arc::clone(&worker);
    at_the_in_flight_read(move || {
        *held_cb.lock().expect("held guard") = Some(WorkerLoadGuard::with_key(worker_cb, None));
    });
    let _ = since.publish_request_room();
    assert!(held.lock().expect("held guard").is_some());
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(950, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "publish_request_room must not overwrite newer 900-token room with stale 1000-token room"
    );
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(850, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "850-token prompt fits published 900-token room after publish_request_room retry"
    );
    *held.lock().expect("held guard") = None;
}

#[test]
fn rejudged_step_seq_check_prevents_stale_room_overwrite() {
    let worker = ready_worker("http://room-seq-rejudged:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
    rule.request_terms = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &[id], None),
        None,
        &clock,
        start,
    );
    let since = admitted
        .member_of(&load_limits, 0, (id, 0))
        .expect("member");
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(950, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "load 0 initially publishes 1000-token room"
    );

    let held = Arc::new(Mutex::new(None));
    let held_cb = Arc::clone(&held);
    let worker_cb = Arc::clone(&worker);
    at_the_in_flight_read(move || {
        *held_cb.lock().expect("held guard") = Some(WorkerLoadGuard::with_key(worker_cb, None));
    });
    let _ = since.rejudged();
    assert!(held.lock().expect("held guard").is_some());
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(950, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "rejudged_step must not overwrite newer 900-token room with stale 1000-token room"
    );
    assert_eq!(
        admitted
            .verdicts(&load_limits, None)
            .for_request(850, 0)
            .overloaded(Role::Single, (id, 0)),
        Some(false),
        "850-token prompt fits published 900-token room after rejudged_step retry"
    );
    *held.lock().expect("held guard") = None;
}

#[test]
fn restated_status_late_load_panic_reopens_unbound_window_but_blocks_finite_limit() {
    use smg_worker::test_support::without_runtime_state;

    let run = |url: &str, mut rule: LoadLimitRule| {
        rule.reopen = 100;
        let worker = without_runtime_state(ready_worker(url, MODEL));
        let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let id = worker_id(&*worker);
        let mut admitted = Admitted::new(1);
        admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
        let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
        let clock = DecisionClock::new();
        let start = Instant::now();
        admitted.staffed(
            &load_limits,
            0,
            (&workers, &[id], None),
            None,
            &clock,
            start,
        );
        let since = admitted
            .member_of(&load_limits, 0, (id, 0))
            .expect("member");

        worker.set_status(WorkerStatus::NotReady);
        let (closed_reopened, closed_faults) =
            admitted.restated_status(Some(url), clock.micros(start + Duration::from_millis(10)));
        assert_eq!((closed_reopened, closed_faults), (false, 0));
        assert!(!load_limits.open());
        load_limits.waits(true);

        worker.set_status(WorkerStatus::Ready);
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let hook = on_worker_load(move |_| {
            if calls_cb.fetch_add(1, SeqCst) == 1 {
                panic_any("second worker.load() panics during restate recheck");
            }
        });
        let (reopened, faults) =
            admitted.restated_status(Some(url), clock.micros(start + Duration::from_millis(20)));
        drop(hook);
        assert_eq!(calls.load(SeqCst), 2);
        assert_eq!(faults, 0);
        assert!(since.load.load_panicked.load(SeqCst));
        let booked = load_limits.book(Part::default(), FIRST);
        if booked {
            load_limits.unbook(FIRST);
        }
        load_limits.waits(false);
        (reopened, load_limits.open(), booked)
    };

    let mut unbound = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    unbound.capacity = Some(OwnLimit::RunningWindow);
    unbound.rest = 100;
    assert_eq!(
        run("http://late-panic-unbound:8000", unbound),
        (true, true, true),
        "unbound load.max_running recovery must report reopened and allow FIFO booking after late load panic"
    );

    let finite = load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None);
    assert_eq!(
        run("http://late-panic-finite:8000", finite),
        (false, false, false),
        "finite candidate.in_flight recovery must stay closed after late load panic"
    );
}
